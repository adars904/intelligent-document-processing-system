# Classifier (CNN) — Phases 1 to 2.6

How the five-class document classifier was built and evaluated. Part of the [Document AI System](../README.md).

## Phase 1 — Baseline and manifest

### Dataset manifest

`generate_manifest.py` walks the `dataset/` folder and produces `manifest.csv`,
the single source of truth for train/val/test split membership used by every
later phase.

- Infers `source` (real/synthetic) from folder name
- Hashes every file to flag exact-duplicate images (`duplicates.csv`)
- 70/15/15 train/val/test split, stratified jointly by `class_name` + `source` + `variant`
- Detects and removes cross-split duplicate leakage

**Run:**
```bash
python classifier/generate_manifest.py --dataset-root dataset --out data/manifest.csv
```

**Output columns:** `filepath, filename, class_name, source, variant, file_hash, split`

### CNN baseline (from scratch)

Plain CNN, no pretrained weights, to establish a floor accuracy before
Phase 2's transfer-learning model. Reads `manifest.csv` directly so
train/val/test membership stays fixed across every phase.

## Phase 2 — Transfer learning

MobileNetV2 transfer learning, 320×320 input, two-phase training:

- **Phase 2A:** frozen base, train classification head only (Adam, lr=1e-3)
- **Phase 2B:** unfreeze last 50 layers of base, fine-tune (Adam, lr=1e-5)

Data augmentation: horizontal flip, rotation, zoom, translation.

### Results (Phase 2, original data only)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| certificate | 1.00 | 1.00 | **1.00** |
| form | 0.65 | 0.88 | **0.75** |
| id_card | 1.00 | 1.00 | **1.00** |
| invoice | 0.86 | 0.57 | **0.68** |
| resume | 0.93 | 0.93 | **0.93** |
| **Overall** | | | **0.886** |

**Test accuracy: 88.6%**

### Known limitation identified in Phase 2

Invoice recall (0.57) and Form precision (0.65) are bounded by RVL-CDIP source
quality. The original RVL-CDIP Invoice and Form images are microfilm scans
from the 1960s–1990s whose text is unreadable at the pixel level for both
human annotators and the model.

**Resolution improvement (160→320) yielded +5.3%; deepening fine-tuning
(30→50 layers) yielded +1.5%. Diminishing returns indicate the remaining
error is a data limitation, not a model capacity limitation.**

## Phase 2.5 — Modern data collection

**1,350 modern images collected** across the three RVL-CDIP classes
(450 each for Invoice, Form, Resume).

| Class | Modern images | Sources |
|---|---|---|
| Resume | 450 | Kaggle Resumes-Images-Datasets (150 × 3 subfolders) |
| Invoice | 450 | Kaggle High-Quality Invoice Images (150 × 3 batches) |
| Form | 450 | Hugging Face FUNSD+ |
| **Total** | **1,350** | |

## Phase 2.6 — Combined retraining

Merged modern data into the original dataset and retrained MobileNetV2 with
identical Phase 2 hyperparameters, plus `class_weight` to handle the ID Card /
Certificate imbalance.

### Results (Phase 2.6, combined data)

**Full test set (858 images — old + modern mixed):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| certificate | 1.00 | 1.00 | **1.00** |
| form | 0.75 | 0.77 | **0.76** |
| id_card | 1.00 | 1.00 | **1.00** |
| **invoice** | **0.82** | **0.77** | **0.79** ⬆️ |
| resume | 0.90 | 0.95 | **0.92** |
| **Overall** | | | **0.887** |

**Test accuracy: 88.69%**

**Modern-only test set (198 images — clean digital documents):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| form | 0.98 | 0.76 | 0.86 |
| invoice | 0.85 | 0.98 | 0.91 |
| resume | 0.93 | 1.00 | 0.96 |
| **Overall** | | | **0.914** |

**Modern-only accuracy: 91.41%**

### Phase 2 → Phase 2.6 comparison

| Class | Phase 2 F1 | Phase 2.6 F1 | Change |
|---|---|---|---|
| certificate | 1.00 | 1.00 | — |
| form | 0.75 | 0.76 | +0.01 |
| id_card | 1.00 | 1.00 | — |
| **invoice** | **0.68** | **0.79** | **+0.11** ⬆️ |
| resume | 0.93 | 0.92 | — |
| **Overall** | 0.886 | 0.887 | +0.001 |

**Key win:** Invoice recall improved from **0.57 → 0.77** on the mixed test
set, and to **0.98** on modern-only data.

**Remaining limitation:** Form recall on modern data is 0.76 — some modern
forms are misclassified as invoices due to overlapping layout structure.

> **Why this matters for Phase 4:** the CNN is only ~89 % accurate, so the label it
> predicts can be wrong. The Phase 4 router therefore cross-checks the predicted class
> against keywords found in the OCR text instead of trusting it blindly.

### Model artifacts

| Artifact | Location |
|---|---|
| Training history | `results/transfer_results_phase25.json` |
| Confusion matrix | `results/confusion_matrix_transfer_phase25.png` |
| Trained model (`transfer_model_phase25.keras`) | **not committed** (`*.keras` is git-ignored); recreate with `python classifier/train_transfer_phase25.py` |
