# Document AI System

**An end-to-end system that recognises scanned documents, reads them with OCR, returns their fields as structured JSON, and sends anything it is unsure about to a person, through a web app, before it is trusted.**

[![CI](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml/badge.svg)](https://github.com/adars904/intelligent-document-processing-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-orange)

---

## Live demo

[![Watch the demo video](https://img.youtube.com/vi/l3bE4Cyq19w/hqdefault.jpg)](https://youtu.be/l3bE4Cyq19w)

**[Watch the demo video](https://youtu.be/l3bE4Cyq19w)**: sign-in, upload, the Check page and the Needs attention queue, using sample documents.

The app runs in a Docker container on an Azure virtual machine. To save cost the machine is switched off when nobody
is using it, so the video is the quickest way to see it. You can also run it yourself in a few minutes
([Installation](#8-installation)) or put your own copy online with [docs/deploy.md](docs/deploy.md).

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
| Current state | Classification, OCR, extraction, REST API, database, the review web app, sign-in (each person sees only their own documents) and a Docker deployment (demo hosted on Azure) work. Roles, https and accuracy on real scans are still open |

### The web app

<table>
<tr>
<td width="50%"><img src="docs/images/upload.png" alt="Upload page showing a résumé identified with 88% confidence"><br><sub><b>Upload.</b> The type is shown as soon as it is identified, then the file is read, filled in and checked.</sub></td>
<td width="50%"><img src="docs/images/check-document.png" alt="Check page: an invoice next to its extracted fields, one field in amber"><br><sub><b>Check.</b> The original on the left, the details on the right. Anything doubtful is amber and says why.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/needs-attention.png" alt="Needs attention list with a plain sentence for each document"><br><sub><b>Needs attention.</b> Only documents the system was unsure about wait for a person.</sub></td>
<td width="50%"><img src="docs/images/home.png" alt="Home page with totals, documents by type and ready versus needs a check"><br><sub><b>Home.</b> What has been read, and what still needs a check.</sub></td>
</tr>
</table>

The documents in these screenshots are generated samples, not real people's records.

---

## 2. Key features

- **Five-class document classifier** built on MobileNetV2 transfer learning.
- **Two-pass OCR** with image clean-up (orientation, denoising, deskew) and word-level confidence.
- **Fixed output schema per document type**, so downstream code always knows what to expect.
- **Built-in verification:** Aadhaar (Verhoeff), GSTIN and PAN checksums; invoice totals and exam marks must add up.
- **Self-checking OCR:** a second, independent reading must agree with the first.
- **Human-in-the-loop by design:** every result carries `extraction_status` and `warnings`.
- **Review web app:** upload, check, correct, confirm and delete documents. Doubtful details are boxed in amber with a plain sentence that says why.
- **Words can overrule a doubtful model:** if the classifier is under 70 % sure and the words on the page clearly point to another type, the words win, and the page says so.
- **Sign-in and private documents:** each person has an account and only sees, edits and deletes their own documents. Passwords are saved as salted hashes, and repeated wrong passwords lock the account for a few minutes.
- **Audit log:** every upload, edit, confirmation and re-read records who did it and what changed.
- **Saved to a database** (SQLite by default, MySQL by setting one variable). The same file is never read twice.
- **Privacy by default:** Aadhaar numbers are masked (`XXXX XXXX 1234`).
- **Project page:** the first page explains what the system does, how it works and which kinds of organisation can use it.
- **Docker image and deployment guide:** one container holds the API, the web app, OCR and the model; a yellow demo notice can be switched on for public demos.
- **Automated tests** that run on every push through GitHub Actions (documents, review queue, sign-in and privacy between users).

---

## 3. How it works

1. **Upload** a scan, PDF or photo.
2. The **classifier** predicts the document type.
3. **OCR** turns the image into text with word positions.
4. The **router** picks the matching extractor and checks that the predicted type agrees with the words on the page.
5. The **extractor** fills the fixed fields for that type.
6. **Validation** runs checksums, arithmetic and agreement checks.
7. The result is returned as JSON with a status: `success`, `needs_review` or `failed`.
8. The **FastAPI** service saves it in the database. In the **web app** a person checks anything doubtful, corrects it
   and confirms it. Every change is written to the audit log.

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
| API and database | FastAPI, SQLAlchemy, SQLite (default) or MySQL (PyMySQL) |
| Web app | Plain HTML, CSS and JavaScript served by the API, no build step |
| Sign-in | Salted PBKDF2 password hashes, session cookie (`HttpOnly`) |
| Deployment | Docker; the demo runs on an Azure virtual machine (Cloud Run and other options in the guide) |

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
    REV["needs_review"]
    FAIL["failed"]
    subgraph APP["6 · API, database and web app"]
        DB[("Database<br/>documents · audit log")]
        WEB["Review web app<br/>check · edit · confirm"]
        DB <--> WEB
    end

    IN --> CNN --> PRE
    TES --> ROU --> EX --> CHK --> OUT
    OUT --> OK
    OUT --> REV
    OUT --> FAIL
    OK --> DB
    REV --> DB
    FAIL --> DB
```

Details and design principles: [docs/architecture.md](docs/architecture.md).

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

### Quick start (Windows, PowerShell)

```powershell
git clone https://github.com/adars904/intelligent-document-processing-system.git
cd intelligent-document-processing-system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow          # only needed for the document-type model
winget install --id oschwartz10612.Poppler -e                 # PDF support (close and reopen the terminal afterwards)
python -m uvicorn api.main:app --reload
```

Tesseract OCR must also be installed ([UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki)). Then open
**http://127.0.0.1:8000/** for the web app, or **http://127.0.0.1:8000/docs** to try the API.
The first time, choose **Create an account** on the sign-in page. Documents saved before sign-in existed
go to the first account you create.

On Linux: `sudo apt-get install -y tesseract-ocr poppler-utils`, and activate the environment with `source .venv/bin/activate`.

**The trained model is not in this repository** (`*.keras` is git-ignored because of its size). Put it at
`models/transfer_model_phase25.keras`, or recreate it with `python classifier/train_transfer_phase25.py`. Without it the
app still works: the document type is then worked out from the words on the page, and the page says so.
On Python 3.10 an older Keras may need a small compatibility copy of the model; this is handled automatically and
explained in [docs/api.md](docs/api.md).

By default results go to a local SQLite file (`docai.db`) and the original files to `uploads/`. To use MySQL, set
`DATABASE_URL` (see [docs/api.md](docs/api.md)).

### Use it without the web app

```bash
python extraction/router.py path/to/scan.pdf --cls invoice --no-raw
```

```python
import sys; sys.path.insert(0, "extraction")
from router import process_document

result = process_document("scan.pdf", predicted_class="invoice")   # class comes from the CNN
print(result["extraction_status"], result["fields"])
```

### Run the tests

```bash
python -m pytest api/tests extraction -q
```

The tests replace the model and the OCR with small fakes, so they run in a few seconds and need neither.

### Run it with Docker

```bash
docker build -t docai .
docker run -p 8080:8080 -e DEMO_MODE=1 docai
```

Then open **http://localhost:8080/**. The image already contains Tesseract, Poppler and TensorFlow, and downloads the
model while it is built. Data is kept inside the container unless you mount a folder; see [docs/deploy.md](docs/deploy.md).

Training and evaluation commands: [docs/development.md](docs/development.md). Putting a demo online: [docs/deploy.md](docs/deploy.md).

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
├── docs/                  architecture, dataset, classifier, OCR, extraction, API, development guide
│   └── images/            screenshots used in this README
├── .github/workflows/     continuous integration
├── Dockerfile             one image with the API, web app, OCR and model download
├── requirements.txt       packages for development and training
├── requirements-deploy.txt   smaller list used inside the Docker image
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
- **Real documents.** A short, informal try on a handful of real files got the type right most of the time, but the details contained small reading errors (for example a wrong digit in a phone number, or an e-mail address missed). That is why every document is checked by a person before it is trusted.
- **Documents unlike the training data** can be given the wrong type. When the model is unsure and the page text is clear, the words overrule it. A person can always choose the type and read the file again.
- **Sign-in is basic.** Each person sees only their own documents, but there are no roles, no e-mail check and no "forgot password". Over plain `http` a password can be read on the network, so put it behind https before using real documents.
- **Classifier:** about 89 % accurate; form and invoice are the weakest classes. The router cross-checks its label against the page text for this reason.

---

## 11. Future improvements

- [x] Phases 1–2.6 — Classifier (baseline, transfer learning, modern data)
- [x] Phase 3 — OCR
- [x] Phase 4 — Extraction for all five classes
- [ ] Phase 5 — Confidence scoring that combines classifier and extraction signals
- [x] Phase 6 — REST API (FastAPI), database, review queue, audit log *(model versioning and roles still open)*
- [x] Phase 7 — Review web app (plain HTML, CSS and JavaScript, no build step)
- [ ] Phase 8 — Test set of real scans, adversarial cases, failure-mode report
- [ ] Phase 9 — Integration, documentation, asynchronous job queue
- [x] Sign-in, with each person seeing only their own documents
- [ ] Roles (for example a reviewer who can see everything) and https
- [ ] Retrain the classifier on real documents collected through the review step
- [x] Deployment: Docker image, deployment guide, demo hosted on Azure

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
| [Deployment](docs/deploy.md) | Put a demo online with Docker: Azure virtual machine example, Cloud Run, any server |

---

## License

[MIT](LICENSE)
