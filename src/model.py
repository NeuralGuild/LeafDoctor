"""DINOv2 Vision Transformer classifier with regularized GELU head and layer-wise LR decay."""

from typing import Dict, List

import timm
import torch
import torch.nn as nn


class LeafDoctorDINOv2(nn.Module):
    """DINOv2 ViT backbone (with register tokens) + LayerNorm/GELU MLP head."""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
        num_classes: int = 2,
        pretrained: bool = True,
        img_size: int = 224,
        drop_rate: float = 0.2,
        drop_path_rate: float = 0.15,
        head_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes

        # dynamic_img_size=True allows 224x224 or 336x336 in addition to native 518x518
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,  # Return pooled embedding rather than default linear head
            img_size=img_size,
            dynamic_img_size=True,
            drop_path_rate=drop_path_rate,
        )

        embed_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(p=drop_rate),
            nn.Linear(embed_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(p=drop_rate * 0.5),
            nn.Linear(head_hidden_dim, num_classes),
        )

    @property
    def num_prefix_tokens(self) -> int:
        """Number of non-spatial prefix tokens (1 CLS + 4 registers = 5 for reg4 DINOv2)."""
        return int(getattr(self.backbone, "num_prefix_tokens", 1))

    def freeze_backbone(self) -> None:
        """Stage 1: freeze DINOv2 weights so the randomly initialized head stabilizes first."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Stage 2: unfreeze the full network for end-to-end fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def get_optimizer_param_groups(
        self,
        head_lr: float = 3e-4,
        backbone_lr: float = 1e-5,
        weight_decay: float = 0.05,
        layer_decay: float = 0.75,
    ) -> List[Dict]:
        """Apply layer-wise learning rate decay across ViT blocks + higher LR for the head."""
        num_blocks = len(getattr(self.backbone, "blocks", []))
        param_groups: Dict[tuple, Dict] = {}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            is_no_decay = (
                param.ndim == 1
                or name.endswith(".bias")
                or "pos_embed" in name
                or "cls_token" in name
                or "reg_token" in name
                or "norm" in name
            )
            wd = 0.0 if is_no_decay else weight_decay

            if name.startswith("head."):
                lr = head_lr
                group_name = "head"
            elif "backbone.blocks." in name:
                block_idx = int(name.split("backbone.blocks.")[1].split(".")[0])
                depth_from_top = max(0, (num_blocks - 1) - block_idx)
                lr = backbone_lr * (layer_decay ** depth_from_top)
                group_name = f"block_{block_idx}"
            elif name.startswith("backbone.norm"):
                lr = backbone_lr
                group_name = "backbone_norm"
            else:
                # Patch embedding, positional embeddings, CLS & register tokens
                lr = backbone_lr * (layer_decay ** num_blocks)
                group_name = "backbone_stem"

            key = (group_name, wd, lr)
            if key not in param_groups:
                param_groups[key] = {"params": [], "lr": lr, "weight_decay": wd}
            param_groups[key]["params"].append(param)

        return list(param_groups.values())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)
