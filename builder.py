import torch.nn as nn
from typing import Any
from mit_semseg.models import ModelBuilder, SegmentationModule
import src.config  # ensures sys.path and load_url patch are applied


def build_model_from_config(
    cfg:             Any,
    weights_encoder: str  = '',
    weights_decoder: str  = '',
    use_softmax:     bool = False,
) -> tuple[nn.Module, nn.Module]:
    """
    Build an encoder and a decoder from a loaded config.

    Args:
        cfg             : loaded config object (from load_config())
        weights_encoder : path to .pth checkpoint, or '' for ImageNet pretrained
        weights_decoder : path to .pth checkpoint, or '' for random init
        use_softmax     : False during training, True during inference

    Returns:
        (encoder, decoder): two nn.Modules, not yet moved to a device
    """
    encoder = ModelBuilder.build_encoder(
        arch=cfg.MODEL.arch_encoder,
        fc_dim=cfg.MODEL.fc_dim,
        weights=weights_encoder,
    )
    decoder = ModelBuilder.build_decoder(
        arch=cfg.MODEL.arch_decoder,
        fc_dim=cfg.MODEL.fc_dim,
        num_class=cfg.DATASET.num_class,
        weights=weights_decoder,
        use_softmax=use_softmax,
    )
    return encoder, decoder


def create_segmentation_module(
    encoder:       nn.Module,
    decoder:       nn.Module,
    cfg:           Any,
    for_inference: bool = False,
) -> SegmentationModule:
    """
    Wrap encoder + decoder into a SegmentationModule.

    Args:
        encoder       : nn.Module from build_model_from_config (use_softmax=False)
        decoder       : nn.Module from build_model_from_config
        cfg           : loaded config object (from load_config())
        for_inference : if True, disables deep supervision (no loss during inference)

    Returns:
        SegmentationModule
    """
    criterion      = nn.NLLLoss(ignore_index=-1)
    deep_sup_scale = None if for_inference else cfg.TRAIN.deep_sup_scale
    return SegmentationModule(encoder, decoder, criterion, deep_sup_scale)