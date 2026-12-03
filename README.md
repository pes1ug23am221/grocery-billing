# Automated Grocery Recognition & Billing System

An end-to-end computer vision billing system that detects grocery items from images, classifies products, verifies brand text via OCR, checks for out-of-distribution/unrecognized items using a Deep SVDD one-class model, and generates itemized Excel bills.

---

## Table of Contents

- [Overview & Architecture](#overview--architecture)
- [Pipeline Workflow](#pipeline-workflow)
- [Repository Structure](#repository-structure)
- [Supported Product Classes & Pricing](#supported-product-classes--pricing)
- [Dataset](#dataset)
- [Installation & Prerequisites](#installation--prerequisites)
- [Usage](#usage)
  - [1. Detection, Classification & OCR Pipeline (`main.py`)](#1-detection-classification--ocr-pipeline-mainpy)
  - [2. Integrated Billing with One-Class Verification (`bill.py`)](#2-integrated-billing-with-one-class-verification-billpy)
  - [3. Training Models](#3-training-models)
- [How Key Components Work](#how-key-components-work)
- [How the One-Class Classifier Eliminates Full Model Retraining](#how-the-one-class-classifier-eliminates-full-model-retraining)

---

## Overview & Architecture

The system combines four complementary stages to achieve reliable, automated checkout billing:

1. **Object Detection (`YOLOv8n`)** — Locates and crops individual grocery items from a multi-item image (`detection.py`, `best.pt`).
2. **Fine-Grained Classification (`EfficientNet-B0`)** — Classifies each cropped product across 16 product classes and selects the higher-confidence prediction between YOLO and EfficientNet-B0 (`models.py`, `classification.py`, `classifier_best.pth`).
3. **OCR Verification (`EasyOCR`)** — Enhances and rotates crops across 10 angles (`0°`, `±30°`, `±45°`, `±60°`, `90°`, `180°`, `270°`) with CLAHE contrast normalization to extract package text and cross-check brand names (`ocr.py`).
4. **One-Class Verification (`Deep SVDD`)** — Evaluates cropped objects against per-product one-class models (`project/models/*.pth`, e.g., `bingo.pth`) to flag potential unknown or mismatched products for manual review (`bill.py`, `one_class_classifier/occ.py`).

---

## Pipeline Workflow

```text
Input Image
   │
   ▼
[1. YOLOv8 Object Detection]  ──► Crops bounding boxes (skips < 50×50 px)
   │
   ▼
[2. EfficientNet-B0 Classifier + EasyOCR]
   │   ├── Picks higher confidence between YOLO & EfficientNet-B0
   │   ├── Runs multi-angle EasyOCR with CLAHE & upscaling
   │   └── Deduplicates overlapping detections (IoU ≥ 0.7)
   │
   ▼
[3. One-Class Deep SVDD Check (bill.py)]
   │   └── Flags items matching a one-class model as "Checking Needed"
   │
   ▼
[4. Output]
   ├── Console itemized summary & Matplotlib visualizations (pipeline.py)
   └── Formatted Excel bill: <image>_bill.xlsx (bill.py)
```

---

## Repository Structure

```text
grocery-billing/
├── model/                          # Model training, evaluation & exported weights
│   ├── best.pt                     # Trained YOLOv8n detection weights
│   ├── classifier_best.pth         # Trained EfficientNet-B0 classifier weights
│   ├── classifier.onnx             # ONNX-exported classifier model
│   ├── data.yaml                   # Dataset configuration (16 classes)
│   ├── train_yolo.py               # YOLOv8n training & validation script
│   ├── train_classifier.py         # EfficientNet-B0 training script
│   ├── test_image.py               # Model evaluation script
│   └── model_test_results.csv      # Evaluation results log
│
├── one_class_classifier/           # Deep SVDD one-class anomaly/product detector
│   ├── occ.py                      # AutoEncoder pretraining + Deep SVDD training/testing
│   └── oneclass_model.pth          # Pretrained one-class model checkpoint
│
└── project/                        # Main inference & billing application
    ├── main.py                     # Runs detection + classification + OCR pipeline on cluster/
    ├── bill.py                     # Integrated billing + one-class verification + Excel export
    ├── config.py                   # Class loading from data.yaml & PRODUCT_PRICES table
    ├── data.yaml                   # 16-class Roboflow dataset config
    ├── models.py                   # YOLO & EfficientNet-B0 loaders and inference helpers
    ├── detection.py                # YOLOv8 object detection and cropping
    ├── classification.py           # Classifier + OCR fusion logic
    ├── ocr.py                      # Multi-angle EasyOCR processor with CLAHE
    ├── pipeline.py                 # Single-image pipeline orchestration & console billing
    ├── utils.py                    # IoU-based duplicate detection removal
    ├── visualization.py            # Bounding-box & cropped-grid Matplotlib plots
    ├── best.pt                     # YOLOv8n weights (for project/ execution)
    ├── classifier_best.pth         # EfficientNet-B0 weights (for project/ execution)
    ├── models/
    │   └── bingo.pth               # One-class Deep SVDD model used by bill.py
    └── utils/                      # Experimental & helper scripts (counter.py, final.py, etc.)
```

---

## Supported Product Classes & Pricing

Defined in `project/data.yaml` (16 classes) and `project/config.py` (prices in ₹, with a fallback `DEFAULT_PRICE = 50.0`):

| ID | Class Name | Configured Price (₹) |
|----|------------|----------------------|
| 0 | `Ariel` | 50.00 *(default)* |
| 1 | `axe perfume` | 50.00 *(default; `axe-perfume` set to 250.00)* |
| 2 | `cinthol-soap` | 40.00 |
| 3 | `comfort` | 90.00 |
| 4 | `dettol` | 80.00 |
| 5 | `garnier-face-cream` | 180.00 |
| 6 | `head-and-shoulder` | 120.00 |
| 7 | `himalya-face-wash` | 120.00 |
| 8 | `loreal` | 220.00 |
| 9 | `maggie` | 30.00 |
| 10 | `nivea-body-lotion` | 200.00 |
| 11 | `ponds-cream` | 150.00 |
| 12 | `savlon-handwash` | 75.00 |
| 13 | `sprite` | 40.00 |
| 14 | `wild-stone-powder` | 160.00 |
| 15 | `wild-stone-soap` | 70.00 |

> You can update `PRODUCT_PRICES` in `project/config.py` to adjust product prices.

---

## Dataset

The dataset images and labels are not included in this repository. The 16-class Roboflow dataset used for training can be downloaded from:

- **Roboflow Universe**: https://universe.roboflow.com/df-m9ost/dataset-qwvlr-2im6q/dataset/1
- **Workspace / Project**: `df-m9ost` / `dataset-qwvlr-2im6q` (Version 1, License: CC BY 4.0)

After downloading in YOLOv8 format, update `path`, `train`, `val`, and `test` in `model/data.yaml` (and `project/data.yaml` if needed) to point to your local dataset directory.

---

## Installation & Prerequisites

Python 3.8+ is recommended. Install the required packages:

```bash
pip install torch torchvision ultralytics easyocr opencv-python pillow numpy pandas openpyxl matplotlib seaborn scikit-learn pyyaml tqdm
```

---

## Usage

All inference scripts should be run from inside the `project/` directory so relative paths (`data.yaml`, `best.pt`, `classifier_best.pth`, `models/`) resolve correctly:

```bash
cd project
```

### 1. Detection, Classification & OCR Pipeline (`main.py`)

1. Place input images (`.jpg`, `.jpeg`, `.png`, `.bmp`) into `project/cluster/`.
2. Run:
   ```bash
   python main.py
   ```
3. Outputs are saved to `project/pipeline_results/`:
   - `<image>_detection_results.png` — Original image with labeled bounding boxes
   - `<image>_classified_objects.png` — Grid of cropped detections
   - `<image>_object_<n>_<class>.png` — Individual cropped product images
   - Console summary with OCR success rate and itemized bill

### 2. Integrated Billing with One-Class Verification (`bill.py`)

1. Place input images into `project/bill_image/`.
2. Ensure one-class `.pth` models (e.g., `bingo.pth`) are in `project/models/`.
3. Run:
   ```bash
   python bill.py
   ```
4. Outputs saved to `project/bill_image/`:
   - `<image>_bill.xlsx` — Formatted Excel receipt with columns `Product Name`, `Quantity`, `Price (₹)`, `Total (₹)`, and `Checking Needed`
   - `combined_bill_<timestamp>.xlsx` — Combined bill when multiple images are processed

### 3. Training Models

- **YOLOv8 Detector (`model/train_yolo.py`)**:
  Trains `yolov8n.pt` for 150 epochs (`imgsz=640`, `batch=16`) using `model/data.yaml`.
  ```bash
  cd model
  python train_yolo.py
  ```
- **EfficientNet-B0 Classifier (`model/train_classifier.py`)**:
  Builds class-organized folders from YOLO labels and trains `efficientnet_b0` for 60 epochs with early stopping (`patience=12`).
  ```bash
  cd model
  python train_classifier.py
  ```
- **One-Class Deep SVDD (`one_class_classifier/occ.py`)**:
  Pretrains an AutoEncoder (50 epochs) and optimizes Deep SVDD (100 epochs) using positive support images in `./support_pics/` and evaluates on `./pics/`.
  ```bash
  cd one_class_classifier
  python occ.py
  ```

---

## How Key Components Work

- **Confidence & OCR Conflict Resolution (`classification.py`, `pipeline.py`)**:
  - Final class is chosen as `max(yolo_confidence, classifier_confidence)`.
  - Items with `final_confidence >= 0.7` are eligible for billing.
  - If EasyOCR detects a conflicting brand with confidence `>= 0.8`, the item is flagged/skipped in `pipeline.py` to avoid misbilling.
- **IoU Deduplication (`utils.py`)**:
  - `deduplicate_objects_by_iou()` sorts detections by `final_confidence` and removes overlapping boxes (`IoU >= 0.7`) sharing either the same YOLO class or final class.
- **Multi-Angle OCR (`ocr.py`)**:
  - Upscales small crops (`< 128px` by `2.0x`, `< 256px` by `1.5x`), applies CLAHE contrast enhancement, and evaluates 10 rotation angles, keeping the highest-confidence text reading.

---

## How the One-Class Classifier Eliminates Full Model Retraining

### The Problem with Standard Multi-Class Pipelines
In a traditional closed-set setup (YOLOv8 + a 16-class EfficientNet-B0 classifier), introducing even a **single new product** (for example, `bingo`) normally forces you to:
1. Collect and label bounding boxes for the new product alongside existing classes.
2. Update `data.yaml` (`nc` and `names`).
3. **Retrain both the YOLOv8 detector and the multi-class EfficientNet-B0 classifier** across all classes so the network learns the new class without forgetting old ones.

### The One-Class Deep SVDD Solution (`occ.py` + `bill.py`)
Instead of retraining `best.pt` or `classifier_best.pth` every time a new item arrives in the store, this project uses **independent, per-product Deep SVDD (`SVDDNet`) one-class models**:

1. **Zero Retraining of Existing Models**:
   - The core 16-class YOLO detector and EfficientNet-B0 classifier remain untouched.
   - To add a new product, you only train a standalone `.pth` file (e.g., `project/models/bingo.pth`) using `one_class_classifier/occ.py`.

2. **Few-Shot, Positive-Only Training (~20 Images)**:
   - `occ.py` only requires **~20 positive images** of the new product in `./support_pics/` — no negative samples, no bounding-box annotations, and no dataset merging with the 16 existing classes.
   - An `efficientnet_b0` backbone (with `features[:4]` frozen for few-shot stability) is first pretrained as an **AutoEncoder** (50 epochs) to initialize a 128-dimensional latent space, then fine-tuned with **Deep SVDD** (100 epochs) to cluster the product's embeddings tightly around a learned `center`.
   - A distance threshold is automatically computed from the support set (`mean(dist) + 2 * std(dist)`).

3. **Plug-and-Play Runtime Integration (`OneClassModelManager` in `bill.py`)**:
   - At startup, `OneClassModelManager` automatically loads every `*.pth` file in `project/models/`.
   - Each detected crop is passed through all loaded one-class models (`predict_all_models()`).
   - Confidence is scored from the squared latent distance to the class `center` relative to `threshold` (`1 - dist / threshold` inside the hypersphere, `exp(-(dist - threshold) / threshold)` outside), flagging a match when `confidence > 0.35`.
   - When a one-class model matches (e.g., `bingo`), `bill.py` annotates the line item as `<predicted_class> (possible product: bingo)` and sets `Checking Needed = Yes` in the exported Excel bill — enabling immediate onboarding of new products with zero downtime or full-model retraining.
