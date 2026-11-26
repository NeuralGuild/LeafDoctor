# LeafDoctor: Real-World Plant Leaf Health Diagnosis (DINOv2 ViT)








**LeafDoctor** is an explainable deep learning system for classifying **healthy vs. damaged** plant leaves (with multi-class disease support) directly from unconstrained real-world field imagery. Built on Meta's self-supervised **DINOv2 Vision Transformer with Registers** (`vit_base_patch14_reg4_dinov2.lvd142m`), trained with **Class-Balanced Focal Loss and Label Smoothing**, and paired with **register-aware ViT Grad-CAM++** lesion heatmaps.

## Highlights

- **Real-World Field Generalization:** Trained and validated on unconstrained outdoor photos (**PlantDoc**) rather than uniform studio backgrounds, achieving **96.19% accuracy** and **99.52% AUROC** on the held-out field test set.
- **Self-Supervised DINOv2 with Registers:** Captures fine-grained leaf texture, venation, and necrotic spots without ImageNet label bias while 4 register tokens suppress background attention artifacts.
- **Imbalance & Noise Resilience:** Combines `WeightedRandomSampler`, inverse-frequency class weights, Focal Loss ($\gamma = 2.0$), and label smoothing ($\epsilon = 0.05$).
- **Visual Explainability (XAI):** Dynamically slices `[CLS]` + 4 register tokens to produce clean **Grad-CAM++** overlays pinpointing exact damaged leaf regions.
- **Modular & Deployable:** Clean PyTorch package supporting Google Colab T4 GPU, Apple Silicon (MPS), CLI batch inference, and a live smartphone camera Gradio web app.

## Benchmark Results (PlantDoc Held-Out Field Test Set)

Evaluated on **236 real-world field images** (`90 healthy`, `146 damaged`) after 10 epochs of two-stage training (3-epoch head warmup + 7-epoch backbone fine-tuning with layer-wise LR decay `0.75` on Google Colab T4 GPU):

| Metric | Score |
| :--- | :---: |
| **Overall Accuracy** | **96.19%** (227 / 236) |
| **Macro-F1 Score** | **95.97%** |
| **Weighted-F1 Score** | **96.19%** |
| **ROC-AUC (AUROC)** | **99.52%** |
| **Best Validation Loss** | **0.0234** (down from 0.0455 at Epoch 1) |

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy** | 94.51% | 95.56% | 95.03% | 90 |
| **Damaged** | 97.24% | 96.58% | 96.91% | 146 |
| **Macro Avg** | **95.87%** | **96.07%** | **95.97%** | **236** |



*(86/90 healthy leaves and 141/146 damaged leaves classified correctly — only 4 false positives and 5 false negatives.)*

## Architecture & Training Scheme

1. **Input & Outdoor Augmentations (`src/dataset.py`):** Resized to `224×224` (14×14 patches → 16×16 spatial grid) with Albumentations random resized crop, flips, brightness/contrast shifts, CLAHE, blur, noise, and `CoarseDropout` occlusion simulation.
2. **Backbone (`src/model.py`):** Pretrained [`timm/vit_base_patch14_reg4_dinov2.lvd142m`](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m) (86.6M parameters, self-supervised on LVD-142M).
3. **Classification Head & Activation:** `LayerNorm → Dropout(0.2) → Linear(768, 512) → GELU → Dropout(0.1) → Linear(512, C)` with Softmax probabilities at inference.
4. **Loss Function (`src/losses.py`):** Class-balanced Focal Loss ($\gamma = 2.0$) with Label Smoothing ($\epsilon = 0.05$).
5. **Two-Stage Schedule (`train.py`):**
   - **Stage 1 (Epochs 1–3):** Freeze DINOv2 backbone; train head at `lr = 3e-4` with AdamW + Cosine Annealing.
   - **Stage 2 (Epochs 4–10):** Unfreeze full backbone at `lr = 1e-5` with layer-wise LR decay (`0.75`), gradient clipping (`1.0`), and mixed precision (AMP).
6. **Explainability (`src/gradcam.py`):** Register-aware ViT Grad-CAM++ targeting `backbone.blocks[-1].norm1`.

## Datasets

Raw image datasets are excluded from this repository via `.gitignore`. Download them directly from the official sources below:

- **PlantDoc (Primary Real-World Field Dataset — 2,598 images, 13 species, 27 classes):**  
  [PlantDoc Official GitHub Repository](https://github.com/pratikkayal/PlantDoc-Dataset)  
  *(Optional improved annotations: [PlantDoc on Roboflow](https://roboflow.com/blog/introducing-an-improved-plantdoc-dataset-for-plant-disease-object-detection))*
- **PlantVillage (Optional Controlled Pre-Training Dataset — 54,303 images, 38 classes):**  
  [PlantVillage on TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/plant_village) | [New Plant Diseases Dataset on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

## Repository Structure

```text
leafdoctor/
├── README.md
├── requirements.txt
├── configs/
│   └── config.py                  # Centralized hyperparameters & experiment config
├── src/
│   ├── __init__.py
│   ├── dataset.py                 # PlantDoc/PlantVillage loader, binary mapping & augmentations
│   ├── model.py                   # DINOv2 ViT backbone, GELU head & layer-wise LR decay
│   ├── losses.py                  # Class-balanced Focal Loss with Label Smoothing
│   ├── gradcam.py                 # Register-aware ViT Grad-CAM & Grad-CAM++ heatmaps
│   └── utils.py                   # Seeding, metrics, confusion matrix & checkpointing
├── notebooks/
│   └── LeafDoctor_Colab.ipynb     # Google Colab T4 GPU training & evaluation notebook
├── results/
│   ├── best_confusion_matrix.png
│   ├── best_classification_report.txt
│   ├── test_metrics.json
│   └── training_history.json
├── docs/
│   └── LeafDoctor_Presentation.pptx
├── train.py                       # Two-stage training pipeline
├── evaluate.py                    # Held-out test evaluation
└── predict.py                     # Single-image / folder inference + Grad-CAM++
```

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/<your-username>/LeafDoctor.git
cd LeafDoctor
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download PlantDoc

```bash
mkdir -p data
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git data/plantdoc
```

### 3. Train

```bash
python train.py \
  --train_dir data/plantdoc/train \
  --val_dir data/plantdoc/test \
  --task binary \
  --backbone vit_base_patch14_reg4_dinov2.lvd142m \
  --img_size 224 \
  --epochs 10 \
  --warmup_epochs 3 \
  --batch_size 32 \
  --output_dir runs/leafdoctor_dinov2
```

*(Pass `--task multiclass` for 27-class PlantDoc diagnosis, or pass multiple folders to `--train_dir` to combine PlantVillage + PlantDoc.)*

### 4. Evaluate

```bash
python evaluate.py \
  --checkpoint runs/leafdoctor_dinov2/best_model.pt \
  --test_dir data/plantdoc/test \
  --task binary \
  --output_dir runs/leafdoctor_dinov2/eval
```

### 5. Predict + Export Grad-CAM++ Lesion Heatmaps

```bash
python predict.py \
  --checkpoint runs/leafdoctor_dinov2/best_model.pt \
  --input path/to/leaf_photo.jpg \
  --output_dir runs/predictions \
  --gradcam
```

## Pretrained Weights

Trained `best_model.pt` weights are hosted in **GitHub Releases** (excluded from git history due to file size). Download `best_model.pt` from the [Releases](https://www.google.com/search?q=https://github.com/%3Cyour-username%3E/LeafDoctor/releases) tab and place it in `runs/leafdoctor_dinov2/best_model.pt`.

## References

- **DINOv2:** Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* ([Meta AI](https://dinov2.metademolab.com/))
- **Vision Transformers Need Registers:** Darcet et al. ([`timm/vit_base_patch14_reg4_dinov2.lvd142m`](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m))
- **PlantDoc Dataset:** Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection* ([GitHub](https://github.com/pratikkayal/PlantDoc-Dataset))
- **Grad-CAM++:** [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)
