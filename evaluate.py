"""Evaluate a trained LeafDoctor checkpoint on a held-out field test directory."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import LeafDataset, get_transforms
from src.model import LeafDoctorDINOv2
from src.utils import (
    compute_metrics,
    save_classification_report,
    save_confusion_matrix,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LeafDoctor on test images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--test_dir", type=str, required=True, help="Test dataset root directory")
    parser.add_argument("--task", choices=["binary", "multiclass"], default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="runs/eval")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    class_names = ckpt["class_names"]
    task = args.task or cfg.get("task", "binary")

    _, val_tf = get_transforms(cfg["img_size"])
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    test_ds = LeafDataset([args.test_dir], task=task, transform=val_tf, class_to_idx=class_to_idx)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = LeafDoctorDINOv2(
        backbone_name=cfg["backbone"],
        num_classes=len(class_names),
        pretrained=False,
        img_size=cfg["img_size"],
        drop_rate=cfg.get("drop_rate", 0.2),
        drop_path_rate=0.0,
        head_hidden_dim=cfg.get("head_hidden_dim", 512),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_targets, all_preds, all_probs = [], [], []
    for images, targets in tqdm(test_loader, desc="Evaluating"):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        all_targets.append(targets.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_probs = np.concatenate(all_probs)

    metrics = compute_metrics(y_true, y_pred, y_probs, class_names)
    report = save_classification_report(
        y_true, y_pred, class_names, str(out_dir / "classification_report.txt")
    )
    save_confusion_matrix(y_true, y_pred, class_names, str(out_dir / "confusion_matrix.png"))
    save_json(metrics, str(out_dir / "test_metrics.json"))

    print("\n=== LeafDoctor Field Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\n" + report)


if __name__ == "__main__":
    main()
