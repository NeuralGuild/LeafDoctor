"""Reproducibility, evaluation metrics, early stopping, and checkpoint utilities."""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """Compute accuracy, macro-F1, weighted-F1, and AUROC."""
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    try:
        if len(class_names) == 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_probs[:, 1]))
        else:
            metrics["auroc"] = float(
                roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
            )
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig_size = max(6, min(18, len(class_names) * 0.7))
    plt.figure(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 15,
        fmt="d",
        cmap="YlGn",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("LeafDoctor Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> str:
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    Path(save_path).write_text(report, encoding="utf-8")
    return report


class EarlyStopping:
    """Stop training when validation macro-F1 stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: Optional[float] = None
        self.counter = 0

    def step(self, score: float) -> bool:
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    class_names: List[str],
    config_dict: Dict,
    metrics: Dict[str, float],
    epoch: int,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "config": config_dict,
            "metrics": metrics,
        },
        path,
    )


def save_json(data: Dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
