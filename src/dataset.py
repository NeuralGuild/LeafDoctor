"""Dataset loading, PlantDoc/PlantVillage label harmonization, and field-robust augmentations."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, WeightedRandomSampler

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Disease keywords found in PlantDoc and PlantVillage class folder names
DISEASE_KEYWORDS = (
    "blight",
    "rust",
    "spot",
    "scab",
    "mold",
    "mildew",
    "virus",
    "mosaic",
    "rot",
    "scorch",
    "mite",
    "bacterial",
    "septoria",
    "yellow",
    "curl",
    "damaged",
    "diseased",
    "unhealthy",
    "infected",
    "canker",
    "greening",
    "haunglongbing",
    "esca",
)


def is_healthy_folder(folder_name: str) -> bool:
    """Infer whether a PlantVillage, PlantDoc, or custom folder represents healthy leaves."""
    name = folder_name.strip().lower()
    if "healthy" in name and "unhealthy" not in name:
        return True
    # PlantDoc healthy folders are named e.g. 'Apple_leaf', 'Tomato_leaf', 'Peach_leaf'
    if any(kw in name for kw in DISEASE_KEYWORDS):
        return False
    if name.endswith("leaf") or name.endswith("leaves"):
        return True
    return False


def get_transforms(img_size: int = 224) -> Tuple[A.Compose, A.Compose]:
    """Field-robust Albumentations pipelines for training and validation/inference."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = A.Compose(
        [
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.70, 1.0),
                ratio=(0.85, 1.15),
                p=1.0,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.RandomRotate90(p=0.5),
            # Simulate harsh outdoor lighting, shadows, and camera color shifts
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=1.0),
                    A.CLAHE(clip_limit=2.0, p=1.0),
                ],
                p=0.75,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
                ],
                p=0.30,
            ),
            # Occlusion robustness (overlapping leaves, twigs, fingers in field photos)
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(int(img_size * 0.05), int(img_size * 0.14)),
                hole_width_range=(int(img_size * 0.05), int(img_size * 0.14)),
                p=0.35,
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )

    val_transform = A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )

    return train_transform, val_transform


class LeafDataset(Dataset):
    """Unified dataset supporting PlantDoc, PlantVillage, combined directories, or custom folders."""

    def __init__(
        self,
        root_dirs: Sequence[str],
        task: str = "binary",
        transform: Optional[A.Compose] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ) -> None:
        if task not in {"binary", "multiclass"}:
            raise ValueError(f"Unsupported task '{task}'. Choose 'binary' or 'multiclass'.")

        self.task = task
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []

        discovered_folders: List[Tuple[str, Path]] = []
        for root in root_dirs:
            root_path = Path(root)
            if not root_path.exists():
                raise FileNotFoundError(f"Dataset directory not found: {root_path}")
            for entry in sorted(root_path.iterdir()):
                if entry.is_dir():
                    discovered_folders.append((entry.name, entry))

        if not discovered_folders:
            raise RuntimeError(f"No class subdirectories found inside: {root_dirs}")

        if task == "binary":
            self.class_names = ["healthy", "damaged"]
            self.class_to_idx = {"healthy": 0, "damaged": 1}
        else:
            if class_to_idx is not None:
                self.class_to_idx = dict(class_to_idx)
                self.class_names = [
                    name for name, _ in sorted(self.class_to_idx.items(), key=lambda kv: kv[1])
                ]
            else:
                unique_names = sorted({name for name, _ in discovered_folders})
                self.class_names = unique_names
                self.class_to_idx = {name: idx for idx, name in enumerate(unique_names)}

        for folder_name, folder_path in discovered_folders:
            if task == "binary":
                label = 0 if is_healthy_folder(folder_name) else 1
            else:
                if folder_name not in self.class_to_idx:
                    continue
                label = self.class_to_idx[folder_name]

            for dirpath, _, filenames in os.walk(folder_path):
                for fname in sorted(filenames):
                    if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                        self.samples.append((os.path.join(dirpath, fname), label))

        if not self.samples:
            raise RuntimeError(f"No valid image files found under: {root_dirs}")

    @property
    def labels(self) -> List[int]:
        return [label for _, label in self.samples]

    def compute_class_weights(self) -> torch.Tensor:
        """Inverse-frequency normalized class weights for Focal Loss alpha."""
        counts = np.bincount(self.labels, minlength=len(self.class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (len(self.class_names) * counts)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    def build_weighted_sampler(self) -> WeightedRandomSampler:
        """Sample rare classes more frequently during training."""
        counts = np.bincount(self.labels, minlength=len(self.class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        sample_weights = [1.0 / counts[label] for label in self.labels]
        return WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, label
