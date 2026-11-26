"""Centralized configuration for LeafDoctor."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class LeafDoctorConfig:
    # Task & Dataset
    task: str = "binary"  # "binary" (healthy vs damaged) or "multiclass"
    train_dirs: List[str] = field(default_factory=lambda: ["data/plantdoc/train"])
    val_dir: str = "data/plantdoc/test"
    img_size: int = 224  # Must be divisible by patch size (14 -> 224, 336, 518)
    num_workers: int = 4

    # Model (DINOv2 with 4 register tokens)
    backbone: str = "vit_base_patch14_reg4_dinov2.lvd142m"
    pretrained: bool = True
    drop_rate: float = 0.2
    drop_path_rate: float = 0.15
    head_hidden_dim: int = 512

    # Loss (Focal Loss + Label Smoothing)
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    use_weighted_sampler: bool = True

    # Two-Stage Training Schedule
    epochs: int = 25
    warmup_epochs: int = 3  # Stage 1: train head only with frozen backbone
    batch_size: int = 16
    head_lr: float = 3e-4
    backbone_lr: float = 1e-5
    layer_decay: float = 0.75
    weight_decay: float = 0.05
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 7

    # System
    seed: int = 42
    use_amp: bool = True
    output_dir: str = "runs/leafdoctor_dinov2"
