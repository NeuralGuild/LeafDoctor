"""Two-stage training pipeline for LeafDoctor (DINOv2 ViT + Focal Loss + Label Smoothing)."""

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import LeafDoctorConfig
from src.dataset import LeafDataset, get_transforms
from src.losses import FocalLossWithLabelSmoothing
from src.model import LeafDoctorDINOv2
from src.utils import (
    EarlyStopping,
    compute_metrics,
    save_checkpoint,
    save_classification_report,
    save_confusion_matrix,
    save_json,
    seed_everything,
)


def parse_args() -> LeafDoctorConfig:
    parser = argparse.ArgumentParser(description="Train LeafDoctor DINOv2 classifier")
    parser.add_argument("--train_dir", nargs="+", required=True, help="One or more training root dirs")
    parser.add_argument("--val_dir", type=str, required=True, help="Validation/field test root dir")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument(
        "--backbone",
        type=str,
        default="vit_base_patch14_reg4_dinov2.lvd142m",
        help="timm DINOv2 backbone name",
    )
    parser.add_argument("--img_size", type=int, default=224, help="Input resolution (multiple of 14)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="runs/leafdoctor_dinov2")
    args = parser.parse_args()

    return LeafDoctorConfig(
        task=args.task,
        train_dirs=args.train_dir,
        val_dir=args.val_dir,
        backbone=args.backbone,
        img_size=args.img_size,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        num_workers=args.num_workers,
        seed=args.seed,
        output_dir=args.output_dir,
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    class_names: list,
    use_amp: bool,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets, all_preds, all_probs = [], [], []

    for images, targets in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)

        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_probs = np.concatenate(all_probs)
    metrics = compute_metrics(y_true, y_pred, y_probs, class_names)
    return running_loss / max(total_samples, 1), metrics, y_true, y_pred


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[LeafDoctor] Device: {device} | Task: {cfg.task} | Backbone: {cfg.backbone}")

    train_tf, val_tf = get_transforms(cfg.img_size)
    train_ds = LeafDataset(cfg.train_dirs, task=cfg.task, transform=train_tf)
    val_ds = LeafDataset(
        [cfg.val_dir], task=cfg.task, transform=val_tf, class_to_idx=train_ds.class_to_idx
    )

    sampler = train_ds.build_weighted_sampler() if cfg.use_weighted_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(
        f"[LeafDoctor] Train samples: {len(train_ds)} | Val samples: {len(val_ds)} "
        f"| Classes ({len(train_ds.class_names)}): {train_ds.class_names}"
    )

    model = LeafDoctorDINOv2(
        backbone_name=cfg.backbone,
        num_classes=len(train_ds.class_names),
        pretrained=cfg.pretrained,
        img_size=cfg.img_size,
        drop_rate=cfg.drop_rate,
        drop_path_rate=cfg.drop_path_rate,
        head_hidden_dim=cfg.head_hidden_dim,
    ).to(device)

    alpha = train_ds.compute_class_weights() if cfg.use_class_weights else None
    criterion = FocalLossWithLabelSmoothing(
        num_classes=len(train_ds.class_names),
        gamma=cfg.focal_gamma,
        alpha=alpha,
        label_smoothing=cfg.label_smoothing,
    ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp and device.type == "cuda")
    early_stopper = EarlyStopping(patience=cfg.early_stopping_patience)

    # Stage 1: Freeze DINOv2 backbone to warm up the GELU MLP head
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        model.get_optimizer_param_groups(
            head_lr=cfg.head_lr,
            backbone_lr=cfg.backbone_lr,
            weight_decay=cfg.weight_decay,
            layer_decay=cfg.layer_decay,
        )
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.warmup_epochs, 1), eta_min=1e-6
    )

    best_f1 = -1.0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        # Transition to Stage 2: Unfreeze backbone with layer-wise LR decay
        if epoch == cfg.warmup_epochs + 1:
            print(f"[LeafDoctor] Epoch {epoch}: Unfreezing DINOv2 backbone for Stage 2 fine-tuning.")
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(
                model.get_optimizer_param_groups(
                    head_lr=cfg.head_lr * 0.5,
                    backbone_lr=cfg.backbone_lr,
                    weight_decay=cfg.weight_decay,
                    layer_decay=cfg.layer_decay,
                )
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(cfg.epochs - cfg.warmup_epochs, 1), eta_min=1e-7
            )

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, cfg.use_amp, cfg.grad_clip_norm
        )
        val_loss, val_metrics, y_true, y_pred = validate(
            model, val_loader, criterion, device, train_ds.class_names, cfg.use_amp
        )
        scheduler.step()

        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"AUROC: {val_metrics['auroc']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            save_checkpoint(
                str(out_dir / "best_model.pt"),
                model,
                train_ds.class_names,
                asdict(cfg),
                val_metrics,
                epoch,
            )
            save_confusion_matrix(
                y_true, y_pred, train_ds.class_names, str(out_dir / "best_confusion_matrix.png")
            )
            save_classification_report(
                y_true, y_pred, train_ds.class_names, str(out_dir / "best_classification_report.txt")
            )

        if epoch > cfg.warmup_epochs and early_stopper.step(val_metrics["macro_f1"]):
            print(f"[LeafDoctor] Early stopping triggered at epoch {epoch}.")
            break

    save_json({"config": asdict(cfg), "history": history}, str(out_dir / "training_history.json"))
    print(f"[LeafDoctor] Training complete. Best Macro-F1: {best_f1:.4f} -> {out_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
