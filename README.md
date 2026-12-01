# Document AI System

**An end-to-end pipeline that recognises scanned documents, reads them with OCR, returns their fields as structured JSON, and sends anything it is unsure about to a human reviewer.**

[![CI](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml/badge.svg)](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-orange)

---

## 1. Project overview

**The problem.** Businesses, colleges and banks still receive invoices, application forms, résumés, ID cards and
certificates as scans and PDFs, and staff retype the details into other systems by hand. It is slow, and typing
errors go unnoticed.

**The solution.** This system does the first pass automatically:

1. It **recognises** what kind of document it is.
2. It **reads** the text with OCR.
3. It **extracts** the important fields into a fixed, predictable JSON structure.
4. It **checks its own work** and marks every result as `success`, `needs_review` or `failed`, so a person only
   looks at the documents that need attention.

**The design goal** is simple: *a wrong value that looks right is worse than no value.* So the system verifies what it
reads and prefers a needless review to a silent mistake.

| | |
|---|---|
| Document types | 5 (invoice, résumé, ID card, certificate, form) |
| Classifier accuracy | 88.7 % (858 test images) |
| Field accuracy | 89.5 % on 50 unseen generated documents |
| Current state | Classification, OCR and extraction complete; API and dashboard planned |

---

## 2. Key features

- **Five-class document classifier** built on MobileNetV2 transfer learning.
- **Two-pass OCR** with image clean-up (orientation, denoising, deskew) and word-level confidence.
- **Fixed output schema per document type**, so downstream code always knows what to expect.
- **Built-in verification:** Aadhaar (Verhoeff), GSTIN and PAN checksums; invoice totals and exam marks must add up.
- **Self-checking OCR:** a second, independent reading must agree with the first.
- **Human-in-the-loop by design:** every result carries `extraction_status` and `warnings`.
- **Privacy by default:** Aadhaar numbers are masked (`XXXX XXXX 1234`).
- **Automated tests** that run on every push through GitHub Actions.

---

## 3. How it works

1. **Upload** a scan, PDF or photo.
2. The **classifier** predicts the document type.
3. **OCR** turns the image into text with word positions.
4. The **router** picks the matching extractor and checks that the predicted type agrees with the words on the page.
5. The **extractor** fills the fixed fields for that type.
6. **Validation** runs checksums, arithmetic and agreement checks.
7. The result is returned as JSON with a status: `success`, `needs_review` or `failed`.

---

## 4. Supported documents

| Document | Fields extracted (fixed schema) |
|---|---|
| **Invoice** | invoice number, invoice and due dates, PO number, subtotal, tax, total, GSTIN, PAN, vendor, e-mail, phone, currency |
| **Résumé** | personal information, education, skills, experience, projects, certifications, achievements, internships |
| **ID card** | type (Aadhaar / employee / student / company), name, ID number, date of birth, gender, address, phone, e-mail, organisation, validity and more |
| **Certificate** | type (10th / 12th / degree / marksheet), holder, parents' names, institution or board, roll number, marks, percentage or CGPA, result, subject-wise marks |
| **Form** | title, label–value pairs, check-boxes, e-mails, phone numbers, dates, filled and empty counts |

Complete field lists: [docs/extraction.md](docs/extraction.md).

---

## 5. Tech stack

| Area | Tools |
|---|---|
| Classification | Python, TensorFlow / Keras, MobileNetV2 (transfer learning), pandas, scikit-learn |
| Image processing | OpenCV, Pillow |
| OCR | Tesseract (`pytesseract`), `pdf2image` + Poppler, PyMuPDF (fallback) |
| Extraction | Rule-based parsing with regular expressions, checksum and arithmetic validation |
| Testing and CI | pytest, GitHub Actions |
| Planned | FastAPI, SQLite, React |

---

## 6. Architecture

```mermaid
flowchart LR
    IN["<b>Input</b><br/>scan · PDF · photo"]
    subgraph CLS["1 · Classifier"]
        CNN["MobileNetV2 CNN<br/>5 classes"]
    end
    subgraph OCR["2 · OCR"]
        PRE["OpenCV<br/>clean · deskew"] --> TES["Tesseract<br/>2 independent passes"]
    end
    subgraph RTR["3 · Router"]
        ROU["Choose extractor<br/>cross-check class vs text"]
    end
    subgraph EXT["4 · Extractors"]
        EX["Invoice · Résumé · ID card<br/>Certificate · Form"]
    end
    subgraph VAL["5 · Validation"]
        CHK["Checksums · arithmetic<br/>OCR agreement · confidence"]
    end
    OUT{"<b>Status</b>"}
    OK["success"]
    REV["needs_review<br/>→ human check"]
    FAIL["failed"]

    IN --> CNN --> PRE
    TES --> ROU --> EX --> CHK --> OUT
    OUT --> OK
    OUT --> REV
    OUT --> FAIL
    OK -.-> NEXT["API · dashboard<br/><i>planned</i>"]
    REV -.-> NEXT
```

Dashed arrows are planned, not built yet. Details and design principles: [docs/architecture.md](docs/architecture.md).

---

## 7. Results

| Component | Result | Evidence |
|---|---|---|
| Classifier (5 classes) | **88.7 %** accuracy on 858 test images; **91.4 %** on modern documents only | [docs/classifier.md](docs/classifier.md) |
| Field extraction | **89.5 %** of fields correct on 50 documents never seen during development | [docs/extraction.md](docs/extraction.md) |
| Review safety net | **20 of 22** documents containing a wrong value were sent to review instead of being auto-accepted | Same 50-document test |

> **Read this honestly.** The extraction numbers come from *generated* documents with known answers. Real scans will
> score lower. Re-measuring on real documents is the next planned step.

**Example output.** Running `python extraction/router.py invoice.png --cls invoice --no-raw` on a generated invoice:

```json
{
  "document_type": "invoice",
  "extraction_status": "needs_review",
  "fields": {
    "invoice_number": "INV-2023-8529",
    "invoice_date": "2025-06-05",
    "due_date": "2025-06-20",
    "subtotal": 90515.0,
    "tax": 16292.7,
    "total": 106807.7,
    "gstin": "07BNDCS7688P1ZK",
    "vendor_name": "Zenith Software Pvt Ltd",
    "currency": "INR"
  },
  "warnings": ["gstin:ocr_disagreement"],
  "ocr_confidence": 94.1,
  "ocr_agreement": 0.976
}
```

Every value matches the document. It is still marked `needs_review` because the two OCR passes disagreed on one
character of the GSTIN. (Output shortened; the real result also lists per-field confidence and the raw text.)

---

## 8. Installation

```bash
git clone https://github.com/adars904/intelligent-document-processing-system.git
cd intelligent-document-processing-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
sudo apt-get install -y tesseract-ocr poppler-utils     # Windows: see docs/development.md
```

**Extract a document:**

```bash
python extraction/router.py path/to/scan.pdf --cls invoice --no-raw
```

```python
import sys; sys.path.insert(0, "extraction")
from router import process_document

result = process_document("scan.pdf", predicted_class="invoice")   # class comes from the CNN
print(result["extraction_status"], result["fields"])
```

**Run the API** (details, MySQL setup and examples: [docs/api.md](docs/api.md)):

```bash
uvicorn api.main:app --reload        # web app: http://127.0.0.1:8000/   API docs: http://127.0.0.1:8000/docs
```

**Run the tests:** `cd extraction && python -m pytest tests -q` and `python -m pytest api/tests -q`

Windows setup, training and evaluation commands: [docs/development.md](docs/development.md).

---

## 9. Project structure

```
.
├── classifier/            CNN: data pipeline, manifest builder, training, evaluation
│   └── experiments/       earlier models, kept for reproducibility
├── extraction/            OCR core, per-class extractors, router, tests/
├── api/                   FastAPI service: upload, database, review, audit log, tests/
├── frontend/              web app (plain HTML/CSS/JS) served by the API at /app/
├── evaluation/            synthetic document generator, scoring, final 50-document results
├── data/                  dataset manifest and class index
├── results/               classifier metrics and confusion matrices
├── notebooks/             OCR learning notebook
├── docs/                  architecture, dataset, classifier, OCR, extraction, development guide
├── .github/workflows/     continuous integration
├── requirements.txt
└── LICENSE
```

---

## 10. Limitations

- **Extraction was tested on generated documents only.** Accuracy on real scans is not yet measured and will be lower.
- **Heavily degraded scans** (blur, low resolution, noise) are mostly sent to review rather than extracted correctly.
- **`success` is not a guarantee.** It means no automatic check failed. On the 50-document test, 2 of 27 auto-accepted documents had a wrong value.
- **Invoices:** header fields and totals only; line-item tables are not extracted.
- **Forms:** only text check-boxes (`[X]`, `☑`) are detected, not drawn boxes.
- **English only.**
- **Classifier:** about 89 % accurate; form and invoice are the weakest classes. The router cross-checks its label against the page text for this reason.

---

## 11. Future improvements

- [x] Phases 1–2.6 — Classifier (baseline, transfer learning, modern data)
- [x] Phase 3 — OCR
- [x] Phase 4 — Extraction for all five classes
- [ ] Phase 5 — Confidence scoring that combines classifier and extraction signals
- [x] Phase 6 — REST API (FastAPI), database, review queue, audit log *(model versioning and login/roles still open)*
- [ ] Phase 7 — Review dashboard (React)
- [ ] Phase 8 — Test set of real scans, adversarial cases, failure-mode report
- [ ] Phase 9 — Integration, documentation, asynchronous job queue

---

## 12. Technical details

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Components, data flow, design principles |
| [Dataset](docs/dataset.md) | Sources, class counts, folder layout |
| [Classifier](docs/classifier.md) | Phases 1–2.6: baseline, transfer learning, per-class results |
| [OCR](docs/ocr.md) | Phase 3 experiments and findings |
| [Extraction](docs/extraction.md) | Schemas, verification checks, results, failure modes |
| [API](docs/api.md) | Endpoints, database, setup, examples |
| [Development guide](docs/development.md) | Setup, running, training, evaluation |

---

## License

[MIT](LICENSE)
