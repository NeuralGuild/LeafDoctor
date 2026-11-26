"""Register-aware ViT Grad-CAM and Grad-CAM++ visualization for DINOv2 leaf diagnosis."""

import math
from typing import Optional

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def make_vit_reshape_transform(num_prefix_tokens: int):
    """Reshape ViT token activations [B, N_prefix + H*W, C] -> [B, C, H, W].

    Critical for DINOv2 with registers: skips BOTH the [CLS] token AND the 4 register
    tokens (num_prefix_tokens=5) before reshaping the remaining spatial patch tokens.
    """

    def reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
        spatial_tokens = tensor[:, num_prefix_tokens:, :]
        num_patches = spatial_tokens.shape[1]
        grid_size = math.isqrt(num_patches)
        if grid_size * grid_size != num_patches:
            raise ValueError(
                f"Expected square patch grid after slicing {num_prefix_tokens} prefix tokens, "
                f"got {num_patches} tokens."
            )
        result = spatial_tokens.reshape(tensor.size(0), grid_size, grid_size, tensor.size(2))
        return result.permute(0, 3, 1, 2).contiguous()

    return reshape_transform


def generate_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    rgb_image_float: np.ndarray,
    target_class: Optional[int] = None,
    method: str = "gradcam++",
) -> np.ndarray:
    """Generate an RGB Grad-CAM heatmap overlay showing damaged leaf regions.

    Args:
        model: Trained LeafDoctorDINOv2 model.
        input_tensor: Normalized tensor of shape [1, 3, H, W] on target device.
        rgb_image_float: Resized RGB image in [0, 1] float32 of shape [H, W, 3].
        target_class: Class index to explain (None explains top predicted class).
        method: "gradcam" or "gradcam++".

    Returns:
        uint8 RGB image with Grad-CAM heatmap overlaid.
    """
    model.eval()
    # Last transformer block's LayerNorm before MLP provides crisp spatial attribution
    target_layers = [model.backbone.blocks[-1].norm1]
    reshape_transform = make_vit_reshape_transform(model.num_prefix_tokens)

    cam_cls = GradCAMPlusPlus if method.lower() == "gradcam++" else GradCAM
    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with cam_cls(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_transform,
    ) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    overlay = show_cam_on_image(rgb_image_float, grayscale_cam, use_rgb=True)
    return overlay


def save_side_by_side_gradcam(
    rgb_image_float: np.ndarray,
    overlay_rgb: np.ndarray,
    label_text: str,
    save_path: str,
) -> None:
    """Save original leaf image alongside its Grad-CAM lesion heatmap."""
    orig_uint8 = np.clip(rgb_image_float * 255.0, 0, 255).astype(np.uint8)
    combined = np.concatenate([orig_uint8, overlay_rgb], axis=1)

    # Add header banner with prediction and confidence
    banner_h = 36
    canvas = np.full((combined.shape[0] + banner_h, combined.shape[1], 3), 24, dtype=np.uint8)
    canvas[banner_h:, :, :] = combined
    cv2.putText(
        canvas,
        label_text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
