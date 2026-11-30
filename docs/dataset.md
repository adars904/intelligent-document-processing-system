# Dataset

Where the training data comes from and how it is organised. Part of the [Document AI System](../README.md).

## Original data (Phases 1–2)

5 document classes, ~4,400 images total.

| Class | Source | Type | Count |
|---|---|---|---|
| Invoice | RVL-CDIP (Hugging Face) | Real | 800 |
| Form | RVL-CDIP | Real | 800 |
| Resume | RVL-CDIP | Real | 800 |
| ID Card | Custom synthetic generator | Synthetic | 1,400 |
| Certificate (10th/12th marksheet, degree) | Custom synthetic generator | Synthetic | 600 |

**Note on ID Card count:** this class contains 4 subtypes generated
independently — Aadhaar-style (~800), Employee ID (~200), Student ID (~200),
and Company ID (~200) — intentionally kept as a single `id_card` class rather
than split into subtypes. This makes it larger than the other 4 classes
(600–800 each). The resulting class imbalance is handled via `class_weight`
during CNN training rather than by downsampling the data.

## Modern data added in Phase 2.5

To address domain shift on modern documents (clean PDFs, digital resumes),
modern images were added for the three RVL-CDIP classes:

| Class | Original (RVL-CDIP) | Modern added | Total |
|---|---|---|---|
| Invoice | 800 | 450 | 1,250 |
| Form | 800 | 450 | 1,250 |
| Resume | 800 | 450 | 1,250 |
| ID Card | 1,400 (synthetic) | 0 | 1,400 |
| Certificate | 600 (synthetic) | 0 | 600 |
| **Total** | **4,400** | **1,350** | **5,750** |

**Modern sources:**
- **Resume:** Resumes-Images-Datasets (Kaggle, ~12.7k images) —
  150 each from Bing_images, Scrapped_Resumes, resume_database
- **Invoice:** High-Quality Invoice Images for OCR (Kaggle, ~8.2k images) —
  150 each from batch_1, batch_2, batch_3
- **Form:** FUNSD+ (Hugging Face, 1,026 images) — 450 sampled

**Rationale:** original training data was entirely historical microfilm scans
(RVL-CDIP) plus synthetic ID Card / Certificate images. Models trained only
on historical scans fail on modern clean documents due to domain shift.
Adding 450 modern images per class teaches the model to recognize document
structure independent of style (scan noise vs clean render).

## Folder structure (after Phase 2.6 merge)

```
dataset/
├── certificate/
├── form/
│   ├── (original RVL-CDIP images)
│   └── form_modern/         # 450 modern
├── id_card/
├── invoice/
│   ├── (original RVL-CDIP images)
│   └── invoice_modern/      # 450 modern
└── resume/
    ├── (original RVL-CDIP images)
    └── resume_modern/       # 450 modern
```
