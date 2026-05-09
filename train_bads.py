"""
Train ResNet50dilated + PPM with Weighted Deep Supervision on ADE20K.

The auxiliary (deep supervision) loss is spatially weighted according to --mode:
    'none'     : W = 1               standard uniform deep supervision (baseline)
    'interior' : W = 1 + alpha*(1-B) up-weights interior pixels
    'boundary' : W = 1 + alpha*B     up-weights boundary pixels

The main head loss is always uniform.  No new parameters, no architectural changes.
Both conditions use identical hyperparameters; only the auxiliary loss differs.

Run both conditions in parallel on two GPUs or two separate instances:

    # Condition A — baseline (standard deep supervision)
    PYTHONPATH=. python scripts/train_bads.py \\
        --cfg   configs/experiments/resnet50_ppm_10epoch.yaml \\
        --mode  none \\
        --output-dir experiments/baseline_scratch

    # Condition B — interior-weighted deep supervision
    PYTHONPATH=. python scripts/train_bads.py \\
        --cfg   configs/experiments/resnet50_ppm_10epoch.yaml \\
        --mode  interior \\
        --alpha 3 \\
        --output-dir experiments/interior_weighted_alpha3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Generator, Optional

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src.config
from src.config import PROJECT_ROOT, DATA_DIR, MIT_DATA_DIR, DEVICE
from src.eval import compute_dataset_miou
from src.models.builder import build_model_from_config
from src.models.bads import WeightedDeepSupModule

from mit_semseg.dataset import TrainDataset
from mit_semseg.lib.nn import user_scattered_collate
from mit_semseg.utils import AverageMeter


# ── Optimizer ─────────────────────────────────────────────────────────────────

def group_weight(module: nn.Module) -> list[dict]:
    """
    Purpose:
        Split module parameters into weight-decay and no-decay groups.
        BatchNorm parameters and all biases are excluded from weight decay,
        matching the original MIT semseg training setup.

    Args:
        module: any nn.Module

    Returns:
        list of two param-group dicts suitable for torch.optim.SGD
    """
    decay:    list = []
    no_decay: list = []

    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.modules.conv._ConvNd)):
            decay.append(m.weight)
            if m.bias is not None:
                no_decay.append(m.bias)          # biases: no decay
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            if m.weight is not None:
                no_decay.append(m.weight)        # BN scale: no decay
            if m.bias is not None:
                no_decay.append(m.bias)          # BN bias:  no decay

    return [{'params': decay}, {'params': no_decay, 'weight_decay': 0.0}]


def make_optimizers(
    encoder: nn.Module,
    decoder: nn.Module,
    cfg:     Any,
) -> tuple[torch.optim.SGD, torch.optim.SGD]:
    """
    Purpose:
        Build one SGD optimizer for the encoder and one for the decoder.
        Separate optimizers allow different learning rates for each component.

    Args:
        encoder: encoder nn.Module
        decoder: decoder nn.Module
        cfg    : loaded experiment config with TRAIN.lr_encoder / lr_decoder etc.

    Returns:
        (opt_encoder, opt_decoder) tuple of SGD optimizers
    """
    opt_enc: torch.optim.SGD = torch.optim.SGD(
        group_weight(encoder),
        lr=cfg.TRAIN.lr_encoder,
        momentum=cfg.TRAIN.beta1,
        weight_decay=cfg.TRAIN.weight_decay,
    )
    opt_dec: torch.optim.SGD = torch.optim.SGD(
        group_weight(decoder),
        lr=cfg.TRAIN.lr_decoder,
        momentum=cfg.TRAIN.beta1,
        weight_decay=cfg.TRAIN.weight_decay,
    )
    return opt_enc, opt_dec


def adjust_lr(
    opts:      tuple[torch.optim.SGD, ...],
    base_lrs:  tuple[float, ...],
    cur_iter:  int,
    max_iters: int,
    lr_pow:    float,
) -> None:
    """
    Purpose:
        Apply polynomial learning rate decay in-place to all optimizers.
        lr(t) = lr_0 * (1 - t / T)^power, decaying to 0 at t=T.

    Args:
        opts     : tuple of optimizers to update
        base_lrs : initial learning rates corresponding to each optimizer
        cur_iter : current global iteration index (0-based)
        max_iters: total iterations at which lr reaches 0
        lr_pow   : polynomial decay exponent (typically 0.9)
    """
    scale: float = (1.0 - cur_iter / max_iters) ** lr_pow
    for opt, base_lr in zip(opts, base_lrs):
        for pg in opt.param_groups:
            pg['lr'] = base_lr * scale


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(
    model:      WeightedDeepSupModule,
    data_iter,
    opts:       tuple[torch.optim.SGD, ...],
    base_lrs:   tuple[float, ...],
    epoch:      int,
    cfg:        Any,
    max_iters:  int,
    start_iter: int,
    device:     str,
    use_wandb:  bool = False,
) -> dict[str, float]:
    """
    Purpose:
        Run one full training epoch: iterate over epoch_iters batches,
        update learning rate each step, log progress every disp_iter steps.

    Args:
        model     : WeightedDeepSupModule in train mode
        data_iter : infinite iterator over the training DataLoader
        opts      : (opt_encoder, opt_decoder)
        base_lrs  : (lr_encoder, lr_decoder) initial values
        epoch     : current epoch number (1-based, for display only)
        cfg       : experiment config
        max_iters : total iterations across all epochs (for LR schedule)
        start_iter: global iteration index at the start of this epoch
        device    : 'cuda', 'mps', or 'cpu'

    Returns:
        dict with 'loss' and 'acc' — epoch averages
    """
    model.train(not cfg.TRAIN.fix_bn)   # keep BN frozen if fix_bn=True
    ave_loss: AverageMeter = AverageMeter()
    ave_acc:  AverageMeter = AverageMeter()
    tic: float = time.time()

    for i in range(cfg.TRAIN.epoch_iters):
        cur_iter: int = start_iter + i
        adjust_lr(opts, base_lrs, cur_iter, max_iters, cfg.TRAIN.lr_pow)

        # Fetch next batch and move to device
        batch: list     = next(data_iter)
        feed_dict: dict = {
            'img_data':  batch[0]['img_data'].to(device),
            'seg_label': batch[0]['seg_label'].to(device),
        }

        for opt in opts:
            opt.zero_grad()

        loss: torch.Tensor
        acc:  torch.Tensor
        loss, acc = model(feed_dict)
        loss.backward()

        for opt in opts:
            opt.step()

        ave_loss.update(loss.item())
        ave_acc.update(acc.item() * 100)

        if i % cfg.TRAIN.disp_iter == 0:
            cur_lr: float = opts[0].param_groups[0]['lr']
            print(
                f'Epoch [{epoch}][{i:4d}/{cfg.TRAIN.epoch_iters}]  '
                f'loss: {ave_loss.average():.4f}  '
                f'acc: {ave_acc.average():.2f}%  '
                f'lr_enc: {cur_lr:.2e}  '
                f'time: {time.time() - tic:.1f}s'
            )
            if use_wandb:
                wandb.log({
                    'train/loss':    ave_loss.average(),
                    'train/acc':     ave_acc.average(),
                    'train/lr_enc':  cur_lr,
                    'train/lr_dec':  opts[1].param_groups[0]['lr'],
                    'train/iter':    cur_iter + i,
                    'train/epoch':   epoch,
                })
            tic = time.time()

    return {'loss': ave_loss.average(), 'acc': ave_acc.average()}


# ── Checkpoint ────────────────────────────────────────────────────────────────

def save_checkpoint(
    model:      WeightedDeepSupModule,
    output_dir: Path,
    epoch:      int,
) -> None:
    """
    Purpose:
        Save encoder and decoder state dicts to output_dir as separate .pth files.

    Args:
        model     : WeightedDeepSupModule whose encoder/decoder to save
        output_dir: directory to write checkpoints into (created if absent)
        epoch     : epoch number used in the filename
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.encoder.state_dict(),
               output_dir / f'encoder_epoch_{epoch}.pth')
    torch.save(model.decoder.state_dict(),
               output_dir / f'decoder_epoch_{epoch}.pth')
    print(f'Saved checkpoint → {output_dir}/{{encoder,decoder}}_epoch_{epoch}.pth')


# ── Validation ────────────────────────────────────────────────────────────────

def evaluate(
    model:         WeightedDeepSupModule,
    val_img_paths: list[Path],
    n:             int,
    device:        str,
) -> float:
    """
    Purpose:
        Compute mIoU on the first n validation images and return as a percentage.

    Args:
        model        : WeightedDeepSupModule (temporarily switched to eval mode)
        val_img_paths: full list of validation image paths
        n            : number of images to evaluate (use len(val_img_paths) for full eval)
        device       : device string passed through to compute_dataset_miou

    Returns:
        mIoU as a percentage (0–100)
    """
    model.eval()
    result: dict = compute_dataset_miou(model, val_img_paths[:n], device=device)
    model.train()
    return result['miou'] * 100.0


# ── Config loading ────────────────────────────────────────────────────────────

def load_experiment_config(cfg_path: str) -> Any:
    """
    Purpose:
        Load an experiment YAML and patch dataset paths to our project layout.
        The MIT config uses paths relative to their repo root; we override them.

    Args:
        cfg_path: path to YAML relative to PROJECT_ROOT

    Returns:
        frozen mit_cfg object with all settings populated
    """
    from mit_semseg.config import cfg as mit_cfg
    mit_cfg.defrost()
    mit_cfg.merge_from_file(str(PROJECT_ROOT / cfg_path))
    # Override dataset paths: data lives in third_party/mit_semseg/data/
    # root_dataset must be the folder containing ADEChallengeData2016/
    mit_cfg.DATASET.root_dataset = str(MIT_DATA_DIR)
    mit_cfg.DATASET.list_train   = str(MIT_DATA_DIR / 'training.odgt')
    mit_cfg.DATASET.list_val     = str(MIT_DATA_DIR / 'validation.odgt')
    mit_cfg.freeze()
    return mit_cfg


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Train ResNet50dilated+PPM with Weighted Deep Supervision on ADE20K'
    )
    p.add_argument('--cfg',        required=True,
                   help='Experiment YAML path relative to project root')
    p.add_argument('--mode',       default='none',
                   choices=['none', 'interior', 'boundary'],
                   help='Auxiliary loss weighting mode. '
                        'none=uniform (baseline), interior=up-weight interior pixels, '
                        'boundary=up-weight boundary pixels')
    p.add_argument('--alpha',      type=float, default=3.0,
                   help='Weighting strength; ignored when mode=none (default: 3.0)')
    p.add_argument('--output-dir', default='experiments/run',
                   help='Directory for checkpoints and logs (default: experiments/run)')
    p.add_argument('--checkpoint-every', type=int, default=2,
                   help='Save checkpoint and evaluate every N epochs (default: 2)')
    p.add_argument('--val-samples', type=int, default=2000,
                   help='Val images per evaluation; 2000 = full val set (default: 2000)')
    p.add_argument('--device',       default=DEVICE,
                   help=f'Device to train on (default: {DEVICE})')
    p.add_argument('--wandb-project', default='bads-segmentation',
                   help='Weights & Biases project name (default: bads-segmentation)')
    p.add_argument('--wandb-run',    default=None,
                   help='W&B run name; auto-generated from mode+alpha if not set')
    p.add_argument('--no-wandb',     action='store_true',
                   help='Disable W&B logging even if wandb is installed')
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args:       argparse.Namespace = parse_args()
    device:     str                = args.device
    output_dir: Path               = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Enable cuDNN auto-tuner for faster convolutions on CUDA
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True

    cfg = load_experiment_config(args.cfg)

    # ── W&B initialisation ────────────────────────────────────────────────────
    use_wandb: bool = _WANDB_AVAILABLE and not args.no_wandb
    if use_wandb:
        run_name: str = args.wandb_run or (
            f'mode={args.mode}' if args.mode == 'none'
            else f'mode={args.mode}_alpha={args.alpha}'
        )
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config={
                'mode':           args.mode,
                'alpha':          args.alpha,
                'arch_encoder':   cfg.MODEL.arch_encoder,
                'arch_decoder':   cfg.MODEL.arch_decoder,
                'lr_encoder':     cfg.TRAIN.lr_encoder,
                'lr_decoder':     cfg.TRAIN.lr_decoder,
                'num_epoch':      cfg.TRAIN.num_epoch,
                'epoch_iters':    cfg.TRAIN.epoch_iters,
                'deep_sup_scale': cfg.TRAIN.deep_sup_scale,
                'batch_size':     cfg.TRAIN.batch_size_per_gpu,
                'weight_decay':   cfg.TRAIN.weight_decay,
                'device':         device,
            },
            dir=str(output_dir),
        )
        print(f'W&B run: {wandb.run.url}')
    else:
        print('W&B logging disabled.')

    # ── Build model ───────────────────────────────────────────────────────────
    print(f'Building {cfg.MODEL.arch_encoder} + {cfg.MODEL.arch_decoder} '
          f'on {device}  [mode={args.mode}, alpha={args.alpha}]')
    encoder, decoder = build_model_from_config(
        cfg,
        weights_encoder='',   # '' = load ImageNet pretrained weights
        weights_decoder='',   # '' = random initialisation
        use_softmax=False,
    )
    crit:  nn.NLLLoss           = nn.NLLLoss(ignore_index=-1)
    model: WeightedDeepSupModule = WeightedDeepSupModule(
        encoder, decoder, crit,
        deep_sup_scale=cfg.TRAIN.deep_sup_scale,
        mode=args.mode,
        alpha=args.alpha,
    ).to(device)

    # Verify no extra parameters were introduced
    total_params:    int = sum(p.numel() for p in model.parameters())
    baseline_params: int = (sum(p.numel() for p in encoder.parameters()) +
                            sum(p.numel() for p in decoder.parameters()))
    assert total_params == baseline_params, \
        f'Parameter count mismatch: {total_params} vs {baseline_params}'
    print(f'Parameters: {total_params:,} (unchanged from baseline)')

    # ── Build data pipeline ───────────────────────────────────────────────────
    dataset_train: TrainDataset = TrainDataset(
        cfg.DATASET.root_dataset,
        cfg.DATASET.list_train,
        cfg.DATASET,
        batch_per_gpu=cfg.TRAIN.batch_size_per_gpu,
    )
    loader_train: DataLoader = DataLoader(
        dataset_train,
        batch_size=1,               # TrainDataset packs batch_per_gpu images internally
        shuffle=False,
        collate_fn=user_scattered_collate,
        num_workers=cfg.TRAIN.workers,
        drop_last=True,
        pin_memory=(device == 'cuda'),   # faster host→GPU transfers on CUDA
    )

    def _infinite(loader: DataLoader) -> Generator:
        """Yield batches forever, restarting the DataLoader when exhausted."""
        while True:
            yield from loader

    # ADE20K has ~10k batches at batch_size=2; training needs 50k iterations
    # total, so the loader must restart automatically rather than raise StopIteration.
    data_iter = _infinite(loader_train)

    # Collect validation image paths
    val_img_paths: list[Path] = sorted(
        (DATA_DIR / 'images' / 'validation').glob('*.jpg')
    )
    print(f'Training images: ~{len(dataset_train):,} | '
          f'Validation images: {len(val_img_paths)}')

    # ── Optimizers and LR schedule ────────────────────────────────────────────
    opt_enc, opt_dec  = make_optimizers(encoder, decoder, cfg)
    opts:     tuple   = (opt_enc, opt_dec)
    base_lrs: tuple   = (cfg.TRAIN.lr_encoder, cfg.TRAIN.lr_decoder)
    # max_iters drives polynomial decay: LR reaches 0 exactly at the final iteration
    max_iters: int    = cfg.TRAIN.epoch_iters * cfg.TRAIN.num_epoch

    # ── Save run metadata ─────────────────────────────────────────────────────
    run_info: dict = {
        'cfg':              args.cfg,
        'mode':             args.mode,
        'alpha':            args.alpha,
        'arch_encoder':     cfg.MODEL.arch_encoder,
        'arch_decoder':     cfg.MODEL.arch_decoder,
        'lr_encoder':       cfg.TRAIN.lr_encoder,
        'lr_decoder':       cfg.TRAIN.lr_decoder,
        'num_epoch':        cfg.TRAIN.num_epoch,
        'epoch_iters':      cfg.TRAIN.epoch_iters,
        'deep_sup_scale':   cfg.TRAIN.deep_sup_scale,
        'checkpoint_every': args.checkpoint_every,
        'val_samples':      args.val_samples,
        'device':           device,
    }
    with open(output_dir / 'run_config.json', 'w') as f:
        json.dump(run_info, f, indent=2)
    print('Run config saved to', output_dir / 'run_config.json')

    # ── Training loop ─────────────────────────────────────────────────────────
    history: list[dict] = []

    for epoch in range(cfg.TRAIN.start_epoch, cfg.TRAIN.num_epoch + 1):
        start_iter: int = (epoch - 1) * cfg.TRAIN.epoch_iters

        stats: dict[str, float] = train_epoch(
            model, data_iter, opts, base_lrs,
            epoch=epoch, cfg=cfg,
            max_iters=max_iters, start_iter=start_iter,
            device=device, use_wandb=use_wandb,
        )

        # Save checkpoint and evaluate every checkpoint_every epochs,
        # and always on the final epoch
        is_checkpoint: bool = (epoch % args.checkpoint_every == 0 or
                               epoch == cfg.TRAIN.num_epoch)
        if is_checkpoint:
            save_checkpoint(model, output_dir, epoch)
            miou: float = evaluate(model, val_img_paths, args.val_samples, device)
            print(f'── Epoch {epoch:2d} │ loss: {stats["loss"]:.4f} │ '
                  f'val mIoU ({args.val_samples} imgs): {miou:.2f}%\n')
            if use_wandb:
                wandb.log({'val/miou': miou, 'val/epoch': epoch})
            history.append({'epoch': epoch, 'loss': stats['loss'], 'miou': miou})
        else:
            print(f'── Epoch {epoch:2d} │ loss: {stats["loss"]:.4f} '
                  f'(no eval this epoch)\n')
            history.append({'epoch': epoch, 'loss': stats['loss'], 'miou': None})

    # ── Save training history ─────────────────────────────────────────────────
    with open(output_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Report final mIoU from the last checkpoint epoch
    final_miou: float | None = next(
        (h['miou'] for h in reversed(history) if h['miou'] is not None), None
    )
    print(f'Training complete.  Final val mIoU: {final_miou:.2f}%')
    if use_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
