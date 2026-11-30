# Document AI System — CNN Classification + OCR Extraction + Human Review

[![CI](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml/badge.svg)](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Phase%204%20of%209-orange)

End-to-end document processing pipeline: classifies scanned documents into 5
types, extracts structured fields via OCR, and routes low-confidence results
to human review. Built as a placement portfolio project.

**Timeline:** Sept 20 – Dec 15, 2026

## Repository layout

```
.
├── doc_ai_extraction/        Phase 4: OCR extraction for all 5 classes
│   ├── extraction/           extractors, router, shared OCR core, tests/
│   └── eval/                 synthetic data generator, scoring script, final 50-document results
├── docs/                     detailed write-ups (Phase 4 notes)
├── notebooks/                learning notebook (OCR from scratch)
├── results/                  CNN metrics, confusion matrices (Phases 1-2.6)
├── train_transfer_phase25.py CURRENT model training (Phase 2.6, combined data)
├── train.py, train_v2.py, train_transfer.py   earlier experiments, kept for reproducibility
├── data_pipeline.py          tf.data input pipeline shared by the training scripts
├── generate_manifest.py      builds manifest.csv from the dataset folder
├── evaluate.py               CNN evaluation (per-class report + confusion matrix)
├── requirements.txt          Python dependencies (Tesseract and Poppler are installed separately)
└── LICENSE                   MIT
```

Quick start for extraction (no GPU, no trained model needed):

```bash
pip install -r requirements.txt && sudo apt-get install -y tesseract-ocr poppler-utils
python doc_ai_extraction/extraction/router.py scan.pdf --cls invoice --no-raw
```

---

# Project phases

- [x] **Phase 1 — CNN baseline + dataset manifest** *(completed)*
- [x] **Phase 2 — Transfer learning (MobileNetV2)** *(completed)*
- [x] **Phase 2.5 — Modern data collection** *(completed)*
- [x] **Phase 2.6 — Combined retraining (old + modern)** *(completed)*
- [x] **Phase 3 — OCR** *(completed)*
- [x] **Phase 4 — Extraction (all 5 classes)** *(completed — validated on synthetic documents only, see below)*
- [ ] Phase 5 — Validation / confidence scoring *(partly started inside Phase 4: per-field checks and a review status already exist; combining CNN confidence + extraction confidence into one score is still to do)*
- [ ] Phase 6 — FastAPI + SQLite + model versioning + audit log
- [ ] Phase 7 — React dashboard
- [ ] Phase 8 — Testing + golden set + adversarial fixtures + Known Failure Modes doc
- [ ] Phase 9 — Integration + docs + Future Work (async job queue)

```
scan / PDF ──► Phase 2.6 CNN ──► predicted class ──┐
                                                    ▼
              Phase 3 OCR (2 passes) ──► Phase 4 router ──► extractor for that class
                                                    │
                                                    ▼
                    JSON: fields + extraction_status (success | needs_review | failed)
                                                    │
                                   Phases 5–7: confidence score → review queue → dashboard
```

---

## Dataset

### Original (Phase 1–2)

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

### Modern data added in Phase 2.5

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

### Folder structure (after Phase 2.6 merge)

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

---

## Phase 1 status

### Task 1 — Dataset manifest ✅ Complete

`generate_manifest.py` walks the `dataset/` folder and produces `manifest.csv`,
the single source of truth for train/val/test split membership used by every
later phase.

- Infers `source` (real/synthetic) from folder name
- Hashes every file to flag exact-duplicate images (`duplicates.csv`)
- 70/15/15 train/val/test split, stratified jointly by `class_name` + `source` + `variant`
- Detects and removes cross-split duplicate leakage

**Run:**
```bash
python generate_manifest.py --dataset-root dataset --out manifest.csv
```

**Output columns:** `filepath, filename, class_name, source, variant, file_hash, split`

### Task 2 — CNN baseline (from scratch) ✅ Complete

Plain CNN, no pretrained weights, to establish a floor accuracy before
Phase 2's transfer-learning model. Reads `manifest.csv` directly so
train/val/test membership stays fixed across every phase.

---

## Phase 2 status — Transfer learning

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

---

## Phase 2.5 status — Modern data collection ✅ Complete

**1,350 modern images collected** across the three RVL-CDIP classes
(450 each for Invoice, Form, Resume).

| Class | Modern images | Sources |
|---|---|---|
| Resume | 450 | Kaggle Resumes-Images-Datasets (150 × 3 subfolders) |
| Invoice | 450 | Kaggle High-Quality Invoice Images (150 × 3 batches) |
| Form | 450 | Hugging Face FUNSD+ |
| **Total** | **1,350** | |

---

## Phase 2.6 status — Combined retraining ✅ Complete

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
| Trained model | `transfer_model_phase25.keras` |
| Training history | `results/transfer_results_phase25.json` |
| Classification report | `results/classification_report_transfer_phase25.json` |
| Confusion matrix | `results/confusion_matrix_transfer_phase25.png` |

---

## Phase 3 — OCR ✅ Complete

**Goal:** Convert document images and PDF pages into OCR text, inspect detected words and their positions/confidence, and prepare the text for downstream field extraction.

**Stack:** OpenCV → Tesseract (`pytesseract`) → `pdf2image` + Poppler for PDF conversion.

**Learning notebook:** `notebooks/phase3_ocr_learning.ipynb`

### What we learned and tested

| Area | Topics covered |
|---|---|
| OpenCV image basics | Image shape `(height, width, channels)`, pixels, RGB/BGR channels, loading and displaying images, grayscale conversion |
| Image preprocessing | Thresholding, adaptive thresholding, Gaussian blur basics, resizing, and comparing preprocessing results |
| Tesseract OCR | Installing/importing `pytesseract`, `image_to_string()`, understanding OCR output, and PSM 6, 7 and 8 |
| OCR bounding boxes and confidence | `image_to_data()`, word text, `left`, `top`, `width`, `height`, confidence scores, looping through detected words, and drawing boxes using `cv2.rectangle()` |
| Blurry-document testing | Comparing original, grayscale and adaptive-threshold images; testing resizing; understanding preprocessing limitations |
| PDF-to-image conversion | Using `pdf2image`, converting PDF pages to images, and passing a converted page to Tesseract |
| OCR text cleaning | Removing surrounding whitespace, normalising whitespace, cleaning unwanted characters with regex, and understanding why line breaks matter for extraction |

### Key concepts learned

- **`image_to_string()` vs `image_to_data()`:** `image_to_string()` returns recognised text. `image_to_data()` provides recognised text along with positional information and confidence values.
- **Confidence is a review signal, not proof of correctness.** Low-confidence text may indicate a problem, while high confidence does not guarantee that the recognised text is correct.
- **Bounding boxes locate text; they do not identify its business meaning.** Determining which number represents an invoice total belongs to Phase 4 — Extraction.
- **PSM affects text recognition.** Different page segmentation modes suit different layouts, such as a full page, a block of text, a line, a word or a character.
- **Preprocessing has limits.** Thresholding or resizing may help some documents, but severe blur can still produce unreadable output.
- **OCR text structure matters.** Removing all line breaks can make it harder to associate field labels with their values.

### Experiment 1 — Clean digital invoice

A clean digital invoice was processed using Tesseract. We inspected the recognised text and word-level confidence information.

This helped demonstrate that OCR can recognise clean printed content effectively, while decorative text and some table labels may still be misread.

### Experiment 2 — Blurry invoice

We compared OCR results from the original image, grayscale conversion, adaptive thresholding and resizing.

**Conclusion:** Preprocessing can help with some difficult images, but severe blur cannot reliably be repaired through preprocessing alone. Unreadable documents should be flagged for human review rather than trusted automatically.

### Experiment 3 — PDF invoice

A real multi-page invoice PDF was converted into page images using `pdf2image`. We then ran OCR on a converted page.

The OCR text contained invoice details and line items, but table columns were sometimes flattened or merged. This showed why extracting structured fields from invoice OCR requires additional rules and validation.

### Decisions carried forward — and what Phase 4 did with each

| Decision from Phase 3 | Relevant phase | Status after Phase 4 |
|---|---|---|
| Use OCR text as the input to field extraction | Phase 4 | ✅ Done. Text is rebuilt from word boxes so each visual row is one line and column gaps are kept. |
| Use `image_to_data()` when word positions and OCR confidence are needed | Phases 4–5 | ✅ Done. Word boxes build the layout text; per-word confidence is checked for every extracted value. |
| Preserve useful line breaks and field labels during text cleaning | Phase 4 | ✅ Done. Label/value pairing depends on it (same row, value on next row, or column-aligned). |
| Convert PDF pages to images before running Tesseract | OCR pipeline integration | ✅ Done. 300 DPI, page by page. Resume extractor falls back to PyMuPDF if Poppler is missing. |
| Flag empty or potentially unreliable OCR output for human review | Phases 5–7 | ✅ Started in Phase 4: every result has `extraction_status` and `warnings`. Phases 5–7 still need to build the score, queue and UI on top. |
| Test OCR configuration against a varied document set before choosing final settings | Testing and integration | ⚠️ Partly. Tested on 270 generated documents in three quality levels. **Not yet tested on real scans** (Phase 8). |

### Known limitations (Phase 3 findings)

- Severely blurred or low-resolution images can produce empty or incorrect OCR text.
- Logos, decorative fonts and unusual layouts may be recognised incorrectly.
- Invoice tables may be flattened, causing columns and values to lose their original relationships.
  *(Phase 4 reads header fields and totals; it does not extract line-item tables.)*
- OCR recognition errors can affect downstream extraction.
- OCR confidence does not guarantee correctness.
  *(Phase 4 adds a second, independent OCR pass because of this — see below.)*
- PDF conversion and OCR need to be handled page by page for multi-page documents.
- The experiments so far do not establish reliable OCR performance across every document type, language or scan quality.

---

## Phase 4 — Extraction ✅ Complete

**Goal:** turn OCR text into a **fixed set of fields per document class**, and say how much each result can be trusted.

Phase 3 produced text. Phase 4 decides what the text *means* (which number is the total, which line is the name) and
attaches checks so wrong values are caught instead of passed on silently.

### What was built

```
doc_ai_extraction/extraction/
├── docai_common.py           shared OCR wrapper (2 passes), label/value parser, Verhoeff checksum, unified result
├── invoice_extractor.py      GST and generic invoices
├── resume_extractor.py       single/two-column resumes, section detection
├── id_card_extractor.py      aadhaar | employee | student | company | other
├── certificate_extractor.py  10th/12th marksheet | degree certificate | marksheet | other
├── form_extractor.py         generic key/value pairs + text checkboxes
├── router.py                 process_document(file, predicted_class)
└── tests/test_extractors.py  12 text-level tests (no OCR needed)
doc_ai_extraction/eval/
├── gen_testdata.py           generates documents + ground truth in several layouts / quality levels
└── evaluate.py               field-level scoring and review-quality metrics
```

### How to use it

```python
from router import process_document

result = process_document("scan.pdf", predicted_class="invoice")   # predicted_class = CNN output
result = process_document(upload_bytes, predicted_class="id_card", filename="card.jpg")   # FastAPI-style
```

Every class returns the **same envelope**:

| Key | Meaning |
|---|---|
| `document_type` | invoice / resume / id_card / certificate / form |
| `extraction_status` | `success` (no automatic check failed), `needs_review`, or `failed` |
| `fields` | the fixed schema for that class (`null` when not found) |
| `field_details` | per field: confidence, evidence, flags |
| `missing_required_fields`, `warnings`, `field_warnings` | what a reviewer should look at |
| `ocr_confidence`, `ocr_agreement` | scan-quality signals |

`success` means *no check failed*. It does **not** guarantee the values are correct.

### Fixed schemas

| Class | Fields |
|---|---|
| id_card | id_type, name, id_number, dob, gender, address, phone, email, organization, designation_or_course, department, blood_group, valid_until |
| certificate | certificate_type, holder_name, father_name, mother_name, institution_or_board, exam_or_degree, roll_number, registration_number, year_of_passing, marks_obtained, total_marks, percentage, cgpa, result, division_or_grade, issue_date, subjects[] |
| form | form_title, key_values[{label, key, value, type, normalized, verified}], checkboxes[], emails[], phones[], dates[], filled_count, empty_count |
| invoice | invoice_number, invoice_date, due_date, po_number, subtotal, tax, total, gstin, pan, email, phone, vendor_name, currency |
| resume | personal_information, education, skills, experience, projects, certifications, achievements, internships |

Aadhaar numbers are **masked** by default (`XXXX XXXX 1234`) because they are sensitive personal data.
Documents that are not one of the five classes are not extracted; the router returns `needs_review` with the raw text.

### How wrong values are caught (feeds Phases 5–7)

1. **Checksums and arithmetic** — Aadhaar (Verhoeff), GSTIN, PAN; subtotal + tax = total; subject marks add up to the total; percentage = obtained / total.
2. **Second OCR pass** — the page is read again with different preprocessing; a value is flagged if the second reading is *similar but different* (e.g. `rohan` vs `tohan`).
3. **Per-word confidence** — each extracted value's words must have Tesseract confidence ≥ 70.
4. **Document stability** — if fewer than 86 % of the words are confirmed by the second pass (`ocr_agreement`), the whole document goes to review. The 0.86 cut-off was set from the development data.
5. **Class cross-check** — the CNN's label is compared with keywords in the OCR text (`classifier_text_mismatch`).
6. **Safe repairs, always reported** — GSTIN check character recomputed from the first 14 characters; Aadhaar `$`→`5`; label typos (`Oue Date`); resume emails split by a space; one-letter email slips corrected from the person's own name.
7. **Critical vs optional fields** — problems on critical fields (e.g. name, ID number) block `success`; problems on optional fields (e.g. organisation on a coloured header) are listed in `field_warnings` only.

### Results

All test documents were **generated** by `doc_ai_extraction/eval/gen_testdata.py` (several layouts per class, three quality levels:
clean / mild scan noise / heavily degraded) with known correct answers.

**Final test — 50 documents never seen during development** (10 per class: 20 clean, 15 mild, 15 heavily degraded; run once, code frozen):

| Measure | Result |
|---|---|
| Field accuracy | **89.5 %** (393 / 439 fields) |
| Documents with every field correct | **28 / 50 = 56 %** — clean 15/20, mild 12/15, heavily degraded 1/15 |
| Documents auto-accepted (`success`) | 27 |
| …of those, containing a wrong value | 2 / 27 (7 %) |
| Wrong documents sent to review | 20 / 22 |
| Correct documents auto-accepted | 25 / 28 |

| Class | Field accuracy | Fully correct docs | Wrong but marked `success` |
|---|---|---|---|
| id_card | 95.9 % | 7 / 10 | 1 / 6 |
| form | 93.7 % | 6 / 10 | 1 / 7 |
| invoice | 89.4 % | 5 / 10 | 0 / 5 |
| certificate | 88.8 % | 4 / 10 | 0 / 4 |
| resume | 75.7 % | 6 / 10 | 0 / 5 |

**Development sets** (used for debugging, so optimistic): field accuracy rose from 84.5 % (first run) to about 89 % after fixes.

> **Read this honestly.** The documents are synthetic and the generator was written together with the extractors,
> so real scans will score lower. These numbers show that the pipeline runs and that the review safety-net works.
> They are **not** a measure of real-world accuracy. Re-measure on real scans (Phase 8) before quoting them.

### Known failure modes (starting point for the Phase 8 document)

- **Heavily degraded scans** (blur + low resolution + noise + skew): about 7 % fully correct. OCR loses label lines or single characters. They are now sent to review instead of guessed.
- **Single-character substitutions in numbers/names** (`I`/`l`, `5`/`3`) can pass if both OCR passes make the same mistake. In the final test, a subject-mark digit was misread on 3 of 4 clean marksheets; the marks-total check caught all three.
- **Labels not read at all**: the field is `null`; optional fields do not block `success` (e.g. blood group).
- **Coloured header text** (organisation name on a blue band): improved by inverting dark regions, still sometimes garbled; flagged `organization_text_looks_garbled`.
- **Forms**: only text check-boxes (`[X]`, `☑`) are detected, not drawn boxes. Label/value pairing needs a colon, a dotted leader or a wide gap.
- **Resumes**: layout-dependent; email repair works only against the person's own name.
- **Invoices**: header fields and totals only — line-item tables are not extracted.
- **English only** was tested. Tesseract's Hindi pack exists but is not wired in.

### How Phase 4 connects to the next phases

| Next phase | What it uses from Phase 4 |
|---|---|
| 5 — Validation / confidence scoring | `field_details[*].confidence`, `warnings`, `ocr_confidence`, `ocr_agreement`; combine with the CNN's softmax probability into one score and set thresholds |
| 6 — FastAPI + SQLite + audit log | `process_document(bytes, predicted_class, filename)`; store the envelope as JSON; log which extractor version produced it |
| 7 — React dashboard | `needs_review` results form the review queue; `field_warnings` / `warnings` say what to check; raw text is returned for side-by-side view |
| 8 — Testing / golden set | `doc_ai_extraction/extraction/tests/` and `doc_ai_extraction/eval/` are the starting point; replace synthetic documents with real ones |
| 9 — Integration | call the CNN, pass its class to `process_document`; add the async job queue |

---

## Requirements

```bash
pip install -r requirements.txt        # numpy, opencv, pytesseract, pdf2image, FastAPI, pandas, pytest, ...
# TensorFlow/Keras is already installed for the CNN; uncomment it in requirements.txt on a fresh machine.
```

Not installable with pip (install separately):
- **Tesseract OCR** — Windows: UB-Mannheim build, then `setx TESSERACT_CMD "C:\Program Files\Tesseract-OCR\tesseract.exe"` if not auto-detected.
- **Poppler** (for PDF input) — Windows: unzip and `setx POPPLER_PATH "C:\poppler\Library\bin"`.
- Linux / Colab: `apt-get install -y tesseract-ocr poppler-utils`

---

## Reproducing

```bash
# 1. Generate manifest
python generate_manifest.py --dataset-root dataset --out manifest.csv

# 2. Train (Phase 2.6 combined)
python train_transfer_phase25.py

# 3. Evaluate the CNN
python evaluate.py --model transfer_model_phase25.keras --tag transfer_phase25

# 4. Phase 4 — extraction tests (no OCR needed)
cd doc_ai_extraction/extraction && python -m pytest tests -q && cd ../..

# 5. Phase 4 — extract one document
python doc_ai_extraction/extraction/router.py scan.pdf --cls invoice --no-raw

# 6. Phase 4 — generate documents with answers and score them
python doc_ai_extraction/eval/gen_testdata.py out 0 my-seed 4,3,3 && python doc_ai_extraction/eval/evaluate.py out
```

