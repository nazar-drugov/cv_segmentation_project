"""
Weighted Deep Supervision for semantic segmentation on ADE20K.

Two weighting modes modify the auxiliary (deep supervision) NLL loss:
    'interior' : W = 1 + alpha * (1 - B)  — up-weights interior pixels
    'boundary' : W = 1 + alpha * B        — up-weights boundary pixels
    'none'     : W = 1                    — standard uniform deep supervision

B is a binary boundary map derived from GT labels: B=1 where any pixel in a
3x3 neighbourhood has a different class label, B=0 elsewhere (interior/void).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter, minimum_filter
from typing import Literal, Optional, Tuple

import src.config
from mit_semseg.models import SegmentationModule


def _batch_boundary_gt(
    seg_label:   torch.Tensor,
    kernel_size: int = 3,
) -> torch.Tensor:
    """
    Purpose:
        Compute a binary boundary map B from a batch of segmentation labels.
        A pixel is a boundary (B=1) if any neighbour within the kernel window
        has a different class label.  Void pixels are excluded: they never
        mark themselves or their neighbours as boundaries.

    Args:
        seg_label  : (N, H, W) int64 — valid classes 0..149, void = -1
        kernel_size: side length of the morphological neighbourhood (must be odd)

    Returns:
        (N, H, W) float32 CPU tensor — 1.0 = boundary pixel, 0.0 = interior or void

    Notes:
        Void pixels receive a sentinel value of -999 so they cannot create
        a max/min difference with any valid label.  The final valid mask
        ensures void pixels are always 0.0 in the output regardless.
    """
    labels: np.ndarray = seg_label.cpu().numpy()   # move to CPU for scipy ops
    N, H, W = labels.shape
    out: np.ndarray = np.zeros((N, H, W), dtype=np.float32)

    for n in range(N):
        label:   np.ndarray = labels[n]            # (H, W) int64
        valid:   np.ndarray = label >= 0           # True where pixel is not void
        label_f: np.ndarray = label.astype(np.float32)
        label_f[~valid] = -999.0                   # sentinel keeps void from triggering boundaries

        # A pixel is a boundary if max and min label in its neighbourhood differ,
        # meaning at least two different classes are present in the window
        out[n] = (
            (maximum_filter(label_f, size=kernel_size) !=
             minimum_filter(label_f, size=kernel_size)) & valid
        ).astype(np.float32)

    return torch.from_numpy(out)   # (N, H, W) float32, still on CPU


class WeightedDeepSupModule(SegmentationModule):
    """
    Weighted Deep Supervision — replaces the uniform auxiliary loss with a
    spatially weighted version during training.

    Weight map construction:
        'interior' mode : W = 1 + alpha * (1 - B)   up-weights interior pixels
        'boundary' mode : W = 1 + alpha * B          up-weights boundary pixels
        'none'     mode : W = 1                      standard uniform deep supervision

    The main segmentation head loss is always standard uniform NLL, identical
    to the unmodified SegmentationModule.  No new parameters are added.

    Args:
        encoder        : ResNet / MobileNet encoder module
        decoder        : *_deepsup decoder (deep supervision is required)
        crit           : NLLLoss(ignore_index=-1)
        deep_sup_scale : scalar weight applied to the auxiliary loss (default 0.4)
        mode           : weighting strategy — 'interior', 'boundary', or 'none'
        alpha          : emphasis strength; ignored when mode='none' (default 3.0)
        boundary_kernel: neighbourhood size for morphological boundary extraction (default 3)
    """

    def __init__(
        self,
        encoder,
        decoder,
        crit,
        deep_sup_scale:  float                                   = 0.4,
        mode:            Literal['interior', 'boundary', 'none'] = 'interior',
        alpha:           float                                   = 3.0,
        boundary_kernel: int                                     = 3,
    ) -> None:
        super().__init__(encoder, decoder, crit, deep_sup_scale)
        self.mode            = mode
        self.alpha           = alpha
        self.boundary_kernel = boundary_kernel

    @staticmethod
    def _weighted_nll(
        pred:       torch.Tensor,
        label:      torch.Tensor,
        weight_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Purpose:
            NLL loss with per-pixel spatial weights, with void pixels excluded
            via explicit masking so the weight map can be applied cleanly
            without leaking weight into void regions.

        Args:
            pred      : (N, C, H, W) log-softmax probabilities
            label     : (N, H, W)    int64 class indices, -1 = void
            weight_map: (N, H, W)    float32 per-pixel weights (>= 1.0 everywhere)

        Returns:
            scalar weighted mean NLL loss over valid (non-void) pixels
        """
        # Clamp label to 0 so index=-1 (void) does not raise a CUDA index error;
        # void pixels are zeroed out by the valid mask before contributing to the sum
        label_safe: torch.Tensor = label.clamp(min=0)
        per_pixel:  torch.Tensor = F.nll_loss(pred, label_safe,
                                              reduction='none')   # (N, H, W)
        valid:      torch.Tensor = (label >= 0).float()           # 0.0 at void pixels
        return (per_pixel * weight_map * valid).sum() / (valid.sum() + 1e-8)

    def forward(
        self,
        feed_dict: dict,
        *,
        segSize: tuple[int, int] | None = None,
    ):
        if segSize is None:
            # ── Training path ────────────────────────────────────────────────

            # Run encoder to produce multi-scale feature maps
            conv_out = self.encoder(feed_dict['img_data'], return_feature_maps=True)

            # ppm_deepsup decoder returns (main_pred, aux_pred) during training
            pred, pred_deepsup = self.decoder(conv_out)

            # Main head: always standard uniform NLL, identical to the baseline
            loss: torch.Tensor = self.crit(pred, feed_dict['seg_label'])

            # Auxiliary head: apply spatial weighting according to chosen mode
            if self.mode == 'none':
                # Standard uniform deep supervision — no spatial reweighting
                loss_deepsup: torch.Tensor = self.crit(
                    pred_deepsup, feed_dict['seg_label'])

            else:
                # Compute binary boundary map B from ground-truth labels
                B: torch.Tensor = _batch_boundary_gt(
                    feed_dict['seg_label'], self.boundary_kernel
                ).to(pred.device)                                  # (N, H, W)

                W: torch.Tensor
                if self.mode == 'interior':
                    # Interior pixels (B=0) receive weight (1 + alpha);
                    # boundary pixels (B=1) receive weight 1
                    W = 1.0 + self.alpha * (1.0 - B)
                else:  # 'boundary'
                    # Boundary pixels (B=1) receive weight (1 + alpha);
                    # interior pixels (B=0) receive weight 1
                    W = 1.0 + self.alpha * B

                loss_deepsup = self._weighted_nll(
                    pred_deepsup, feed_dict['seg_label'], W)

            # Combine main loss and scaled auxiliary loss
            loss = loss + self.deep_sup_scale * loss_deepsup

            acc: torch.Tensor = self.pixel_acc(pred, feed_dict['seg_label'])
            return loss, acc

        else:
            # ── Inference path ───────────────────────────────────────────────

            # Switch decoder to softmax mode so it returns upsampled probabilities
            # instead of the log-softmax tuple produced during training
            was: bool = self.decoder.use_softmax
            self.decoder.use_softmax = True
            pred = self.decoder(
                self.encoder(feed_dict['img_data'], return_feature_maps=True),
                segSize=segSize,
            )
            self.decoder.use_softmax = was
            return pred


# Backward-compatibility alias for any code that imports the old class name
BADSSegmentationModule = WeightedDeepSupModule
