import numpy as np
import torch
import torch.nn as nn
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torchvision import transforms
from typing import Any
from tqdm import tqdm

import src.config  # ensures sys.path and load_url patch are applied
from src.config import DATA_DIR, MIT_DATA_DIR, NUM_CLASSES, DEVICE
from src.models.bads import _batch_boundary_gt
from mit_semseg.utils import intersectionAndUnion, colorEncode

# ── ImageNet normalization ─────────────────────────────────────────────────────
# Applied to every image before passing to the model.
# Values match the mean/std used when the encoder was pretrained on ImageNet.
NORMALIZE: transforms.Normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std =[0.229, 0.224, 0.225],
)

# ── ADE20K color palette ───────────────────────────────────────────────────────
# (150, 3) uint8 array — one RGB color per class, used by colorEncode.
COLORS: np.ndarray = scipy.io.loadmat(str(MIT_DATA_DIR / 'color150.mat'))['colors']


def compute_dataset_miou(
    model:         nn.Module,
    val_img_paths: list[Path],
    num_classes:   int = NUM_CLASSES,
    input_size:    int = 384,
    device:        str = DEVICE,
) -> dict[str, Any]:
    """
    Purpose:
        Compute mIoU over a list of validation images by globally accumulating
        intersection and union across all images, then dividing once at the end.
        This gives equal weight to every pixel in the dataset.

    Args:
        model         : SegmentationModule in eval mode, already on device
        val_img_paths : list of Paths to validation .jpg images
        num_classes   : number of classes (150 for ADE20K)
        input_size    : images are resized to (input_size, input_size) before inference
        device        : 'cpu', 'mps', or 'cuda'

    Returns:
        dict with:
            'miou'      : float  — mean IoU across all 150 classes
            'per_class' : ndarray (150,) — per-class IoU

    Notes:
        Labels use the mit_semseg convention: void = -1, classes = 0..149.
        intersectionAndUnion handles void pixels internally by shifting indices.
        Accumulate over the full dataset before dividing — never average per-image.
    """
    # Accumulators for intersection and union, one entry per class
    total_inter: np.ndarray = np.zeros(num_classes)
    total_union: np.ndarray = np.zeros(num_classes)

    model.eval()
    with torch.no_grad():
        for img_path in tqdm(val_img_paths, desc='Evaluating'):
            # Load image and record original dimensions for upsampling predictions back
            img: Image.Image = Image.open(img_path).convert('RGB')
            H_orig: int = img.size[1]
            W_orig: int = img.size[0]

            # Load annotation: raw PNG values 1..150 → subtract 1 → classes 0..149, void = -1
            ann_path: Path      = DATA_DIR / 'annotations' / 'validation' / (img_path.stem + '.png')
            label: torch.Tensor = torch.from_numpy(np.array(Image.open(ann_path))).long() - 1

            # Resize image to fixed input_size for the network, then convert to normalized tensor
            img_r: Image.Image  = img.resize((input_size, input_size), Image.BILINEAR)
            img_t: torch.Tensor = torch.from_numpy(np.array(img_r)).permute(2, 0, 1).float() / 255.0
            img_t = NORMALIZE(img_t).unsqueeze(0).to(device)   # (1, 3, input_size, input_size)

            # Run inference: segSize upsamples predictions back to original image resolution
            probs: torch.Tensor    = model({'img_data': img_t}, segSize=(H_orig, W_orig))
            pred_label: np.ndarray = probs[0].argmax(dim=0).cpu().numpy()   # (H_orig, W_orig)

            # Accumulate intersection and union for this image
            inter, union = intersectionAndUnion(pred_label, label.numpy(), num_classes)
            total_inter += inter
            total_union += union

    # Divide accumulated intersection by accumulated union — identical to MIT's eval.py.
    # Run on the full validation set so all classes have nonzero union.
    per_class: np.ndarray = total_inter / (total_union + 1e-10)
    return {'miou': float(per_class.mean()), 'per_class': per_class}


def compute_boundary_interior_pixel_accuracy(
    model:           nn.Module,
    val_img_paths:   list[Path],
    input_size:      int = 384,
    device:          str = DEVICE,
    boundary_kernel: int = 3,
) -> dict[str, Any]:
    """
    For each validation image, compute predictions and split valid pixels using
    the same boundary map definition as WeightedDeepSupModule (3x3 morphology
    on GT labels in bads.py: _batch_boundary_gt).

    Accumulates globally (micro-average over all pixels in the evaluated set):

        boundary_acc  : fraction of boundary pixels (B=1, label >= 0) with pred == gt
        interior_acc  : fraction of interior pixels (B=0, label >= 0) with pred == gt

    Void pixels (label == -1) are excluded from both groups.
    """
    n_boundary_correct:   int = 0
    n_boundary_total:     int = 0
    n_interior_correct:   int = 0
    n_interior_total:     int = 0

    model.eval()
    with torch.no_grad():
        for img_path in tqdm(val_img_paths, desc='boundary/interior acc'):
            img: Image.Image = Image.open(img_path).convert('RGB')
            H_orig: int = img.size[1]
            W_orig: int = img.size[0]

            ann_path: Path      = DATA_DIR / 'annotations' / 'validation' / (img_path.stem + '.png')
            label_t: torch.Tensor = torch.from_numpy(np.array(Image.open(ann_path))).long() - 1

            img_r: Image.Image  = img.resize((input_size, input_size), Image.BILINEAR)
            img_t: torch.Tensor = torch.from_numpy(np.array(img_r)).permute(2, 0, 1).float() / 255.0
            img_t = NORMALIZE(img_t).unsqueeze(0).to(device)

            probs: torch.Tensor = model({'img_data': img_t}, segSize=(H_orig, W_orig))
            pred_np: np.ndarray = probs[0].argmax(dim=0).cpu().numpy()

            label_np: np.ndarray = label_t.numpy()
            valid: np.ndarray = label_np >= 0

            # (1, H, W) long — same convention as training
            B_t: torch.Tensor = _batch_boundary_gt(
                label_t.unsqueeze(0), kernel_size=boundary_kernel)
            boundary_mask: np.ndarray = (B_t.squeeze(0).numpy() > 0.5) & valid
            interior_mask: np.ndarray = (~boundary_mask) & valid

            correct: np.ndarray = pred_np == label_np

            n_boundary_correct += int(np.sum(correct & boundary_mask))
            n_boundary_total   += int(np.sum(boundary_mask))
            n_interior_correct += int(np.sum(correct & interior_mask))
            n_interior_total   += int(np.sum(interior_mask))

    bd_acc: float = (
        float(n_boundary_correct / n_boundary_total) if n_boundary_total > 0 else float('nan')
    )
    in_acc: float = (
        float(n_interior_correct / n_interior_total) if n_interior_total > 0 else float('nan')
    )
    return {
        'boundary_accuracy': bd_acc,
        'interior_accuracy': in_acc,
        'boundary_correct': n_boundary_correct,
        'boundary_total': n_boundary_total,
        'interior_correct': n_interior_correct,
        'interior_total': n_interior_total,
    }


def visualize_prediction(
    model:    nn.Module,
    img_path: Path,
    device:   str = DEVICE,
) -> None:
    """
    Purpose:
        Load one validation image, run the model, and display a side-by-side
        figure: original image | ground truth | prediction.
        Also prints the per-image mIoU over classes present in the ground truth.

    Args:
        model    : SegmentationModule in eval mode, already on device
        img_path : Path to a validation .jpg image
        device   : 'cpu', 'mps', or 'cuda'

    Returns:
        None
    """
    # Load image and record original dimensions
    img: Image.Image = Image.open(img_path).convert('RGB')
    H_orig: int = img.size[1]
    W_orig: int = img.size[0]

    # Load annotation in mit_semseg convention (void = -1)
    ann_path: Path      = DATA_DIR / 'annotations' / 'validation' / (img_path.stem + '.png')
    label: torch.Tensor = torch.from_numpy(np.array(Image.open(ann_path))).long() - 1

    # Resize and normalize image for the network
    img_r: Image.Image  = img.resize((384, 384), Image.BILINEAR)
    img_t: torch.Tensor = torch.from_numpy(np.array(img_r)).permute(2, 0, 1).float() / 255.0
    img_t = NORMALIZE(img_t).unsqueeze(0).to(device)   # (1, 3, 384, 384)

    # Run inference: segSize upsamples back to original resolution
    model.eval()
    with torch.no_grad():
        probs: torch.Tensor    = model({'img_data': img_t}, segSize=(H_orig, W_orig))
    pred_label: np.ndarray = probs[0].argmax(dim=0).cpu().numpy()   # (H_orig, W_orig)

    # Colorize ground truth and prediction using the ADE20K palette
    gt_colored:   np.ndarray = colorEncode(label.numpy(), COLORS)
    pred_colored: np.ndarray = colorEncode(pred_label,    COLORS)

    # Display side-by-side
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.array(img_r));  axes[0].set_title('Original');     axes[0].axis('off')
    axes[1].imshow(gt_colored);       axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_colored);     axes[2].set_title('Prediction');   axes[2].axis('off')
    plt.tight_layout()
    plt.show()

    # Compute per-image mIoU only over classes present in the ground truth
    inter, union = intersectionAndUnion(pred_label, label.numpy(), NUM_CLASSES)
    per_class: np.ndarray       = inter / (union + 1e-10)
    present_classes: np.ndarray = np.array([(label.numpy() == c).sum() for c in range(NUM_CLASSES)]) > 0
    print(f'mIoU: {per_class[present_classes].mean() * 100:.1f}%')