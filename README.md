# Document AI System

**Classify scanned documents, extract their fields with OCR, and send anything uncertain to human review.**

[![CI](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml/badge.svg)](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-orange)

Organisations still key in data from scanned invoices, forms, résumés, ID cards and certificates by hand.
This project automates that: it recognises the document type, reads it with OCR, returns a fixed set of fields as JSON,
and **flags results it does not trust** so a person checks them instead of a wrong value slipping through.

## How it works

```
scan / PDF ─▶ CNN classifier ─▶ OCR (2 passes) ─▶ router ─▶ extractor for that class ─▶ JSON
                  (5 classes)    Tesseract+OpenCV                                  │
                                                           success │ needs_review │ failed
```

| Step | What it does |
|---|---|
| Classifier | MobileNetV2 predicts: `invoice`, `form`, `resume`, `id_card`, `certificate` |
| OCR | Cleans the image, reads it twice with different settings, keeps word positions and confidence |
| Router | Picks the extractor and cross-checks the CNN label against the words on the page |
| Extractor | Fills a fixed schema per class and verifies it (checksums, arithmetic, second OCR pass) |

More detail: [docs/architecture.md](docs/architecture.md).

## Results at a glance

| Component | Result | Evidence |
|---|---|---|
| Classifier (5 classes) | **88.7 %** accuracy on 858 test images (91.4 % on modern documents only) | Mixed real + synthetic data, see [docs/classifier.md](docs/classifier.md) |
| Field extraction | **89.5 %** of fields correct on 50 documents never seen during development | [docs/extraction.md](docs/extraction.md) |
| Review safety net | **20 of 22** documents with a wrong value were sent to review instead of auto-accepted | Same 50-document test |

> **Important:** the extraction numbers come from *generated* documents with known answers. Real scans will score lower.
> Re-measuring on real documents is the next planned step. Details and failure modes are in
> [docs/extraction.md](docs/extraction.md).

## Example output

Running the extractor on a generated invoice (`python extraction/router.py invoice.png --cls invoice --no-raw`):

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

Every value here matches the document. It is still marked `needs_review` because the two OCR passes disagreed on one
character of the GSTIN. The system prefers a needless review to a silent mistake. (Output shortened; the real result also
lists per-field confidence and the raw text.)

## Supported documents

| Class | Fields extracted (fixed schema) |
|---|---|
| Invoice | invoice number, dates, PO number, subtotal, tax, total, GSTIN, PAN, vendor, contact, currency |
| Résumé | personal information, education, skills, experience, projects, certifications |
| ID card | type (Aadhaar / employee / student / company), name, ID number, date of birth, address, validity and more |
| Certificate | type (10th / 12th / degree / marksheet), holder, institution, roll number, marks, percentage / CGPA, result |
| Form | title, label–value pairs, check-boxes, e-mails, phones, dates |

Aadhaar numbers are masked by default (`XXXX XXXX 1234`). Full schemas are in [docs/extraction.md](docs/extraction.md).

## Quick start

```bash
git clone https://github.com/adars904/intelligent-document-processing-system.git
cd intelligent-document-processing-system
pip install -r requirements.txt
sudo apt-get install -y tesseract-ocr poppler-utils      # Windows: see docs/development.md

python extraction/router.py path/to/scan.pdf --cls invoice --no-raw
```

From Python:

```python
import sys; sys.path.insert(0, "extraction")
from router import process_document

result = process_document("scan.pdf", predicted_class="invoice")   # class comes from the CNN
print(result["extraction_status"], result["fields"])
```

Run the tests: `cd extraction && python -m pytest tests -q`. Setup details for Windows, training and evaluation are in
[docs/development.md](docs/development.md).

## Repository layout

```
.
├── classifier/            CNN: data pipeline, manifest builder, training, evaluation
│   └── experiments/       earlier models, kept for reproducibility
├── extraction/            OCR core, per-class extractors, router, tests/
├── evaluation/            synthetic document generator, scoring, final 50-document results
├── data/                  dataset manifest and class index
├── results/               classifier metrics and confusion matrices
├── notebooks/             OCR learning notebook
├── docs/                  architecture, dataset, classifier, OCR, extraction, development guide
├── .github/workflows/     continuous integration
├── requirements.txt
└── LICENSE
```

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Components, data flow, design principles |
| [Dataset](docs/dataset.md) | Sources, class counts, folder layout |
| [Classifier](docs/classifier.md) | Phases 1–2.6: baseline, transfer learning, results per class |
| [OCR](docs/ocr.md) | Phase 3 experiments and findings |
| [Extraction](docs/extraction.md) | Schemas, verification checks, results, failure modes |
| [Development guide](docs/development.md) | Setup, running, training, evaluation |

## Known limitations

- **Tested on generated documents only** for extraction; real-scan accuracy is unmeasured.
- **Heavily degraded scans** (blur, low resolution, noise) are mostly sent to review rather than extracted correctly.
- **Invoices:** header fields and totals only; line-item tables are not extracted.
- **Forms:** only text check-boxes (`[X]`, `☑`) are detected, not drawn boxes.
- **English only.**
- The classifier is about 89 % accurate; its weakest classes are form and invoice. The router cross-checks its label against the text for this reason.

## Roadmap

- [x] Phases 1–2.6 — Classifier (baseline, transfer learning, modern data)
- [x] Phase 3 — OCR
- [x] Phase 4 — Extraction for all five classes
- [ ] Phase 5 — Confidence scoring that combines classifier and extraction signals
- [ ] Phase 6 — REST API (FastAPI), database, model versioning, audit log
- [ ] Phase 7 — Review dashboard (React)
- [ ] Phase 8 — Test set of real scans, adversarial cases, failure-mode report
- [ ] Phase 9 — Integration, documentation, asynchronous job queue

## License

[MIT](LICENSE)
