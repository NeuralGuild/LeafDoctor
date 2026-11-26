"""Single-image or folder inference with optional register-aware ViT Grad-CAM lesion heatmaps."""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.gradcam import generate_gradcam_overlay, save_side_by_side_gradcam
from src.model import LeafDoctorDINOv2
from src.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LeafDoctor inference & Grad-CAM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--input", type=str, required=True, help="Image file or folder of images")
    parser.add_argument("--output_dir", type=str, default="runs/predictions")
    parser.add_argument("--gradcam", action="store_true", help="Export Grad-CAM++ lesion heatmaps")
    parser.add_argument("--cam_method", choices=["gradcam", "gradcam++"], default="gradcam++")
    return parser.parse_args()


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    class_names = ckpt["class_names"]
    img_size = cfg["img_size"]

    _, val_tf = get_transforms(img_size)
    model = LeafDoctorDINOv2(
        backbone_name=cfg["backbone"],
        num_classes=len(class_names),
        pretrained=False,
        img_size=img_size,
        drop_rate=cfg.get("drop_rate", 0.2),
        drop_path_rate=0.0,
        head_hidden_dim=cfg.get("head_hidden_dim", 512),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    image_paths = collect_images(Path(args.input))
    results = []

    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[Warning] Skipping unreadable image: {img_path}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, (img_size, img_size)).astype(np.float32) / 255.0
        tensor = val_tf(image=rgb)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = class_names[pred_idx]
        confidence = float(probs[pred_idx])

        entry = {
            "image": str(img_path),
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(class_names, probs)},
        }

        if args.gradcam:
            overlay = generate_gradcam_overlay(
                model=model,
                input_tensor=tensor,
                rgb_image_float=rgb_resized,
                target_class=pred_idx,
                method=args.cam_method,
            )
            cam_path = out_dir / f"{img_path.stem}_gradcam.png"
            save_side_by_side_gradcam(
                rgb_resized,
                overlay,
                f"{pred_label} ({confidence * 100:.1f}%)",
                str(cam_path),
            )
            entry["gradcam_path"] = str(cam_path)

        results.append(entry)
        print(f"{img_path.name} -> {pred_label} ({confidence * 100:.1f}%)")

    save_json({"predictions": results}, str(out_dir / "predictions.json"))
    print(f"[LeafDoctor] Saved {len(results)} prediction(s) to {out_dir / 'predictions.json'}")


if __name__ == "__main__":
    main()
