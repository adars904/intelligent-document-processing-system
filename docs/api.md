# API

A FastAPI service that wraps the whole pipeline: a user uploads a document, the
CNN guesses its type, OCR reads it, the extractor pulls out the fields, and the
result is stored in a database. A person can then review, correct and approve it.
Every change is written to an audit log.

```
upload -> check file -> duplicate? -> save file -> CNN -> OCR + extraction -> database
                                                                        |
                                              review queue <- edit / approve (audit log)
```

## Run it

From the repository root:

```bash
pip install -r requirements.txt
pip install tensorflow            # only needed for the classifier
uvicorn api.main:app --reload
```

Open <http://127.0.0.1:8000/docs> to try every endpoint in the browser.

The trained model must be at `models/transfer_model_phase25.keras`
(it is not stored in git). Without it the API still runs; the document type is
then guessed from the OCR text and a warning is added.

## Web app

The API also serves a web app, so there is nothing else to install or start.
After `uvicorn api.main:app --reload`, open <http://127.0.0.1:8000/> (it redirects to `/app/`).

| Screen | Address | What it does |
|---|---|---|
| Overview | `/app/#/` | Explains the product (public page) |
| Home | `/app/#/home` | Totals, charts, recent documents |
| Upload documents | `/app/#/upload` | Choose a type or leave it on automatic, add files, see each file's result |
| Needs attention | `/app/#/attention` | Documents waiting for a person, with a plain-English reason |
| Check a document | `/app/#/check/<id>` | Original on the left, details on the right; doubtful details in amber; confirm and save |

The web app is plain HTML, CSS and JavaScript in the `frontend/` folder (no build step).
Each file has one job: `api.js` talks to the API, `text.js` turns warnings into plain English,
and there is one file per screen. The "Working as" box (top right) is saved in the browser and
written to the audit log as `uploaded_by` / `changed_by`.

### Older Keras versions

The model was saved with Keras 3.13. Keras 3.13 needs Python 3.11 or newer. On Python 3.10 the newest
Keras is 3.12, which refuses the file with `Unrecognized keyword arguments passed to Dense: {'quantization_config': None}`.
The API handles this by itself: it makes a cleaned copy `models/transfer_model_phase25_oldkeras.keras`
(only an empty setting is removed; the learned weights are not touched) and loads that. Predictions are identical.
The copy is rebuilt only if the original model file changes.

## Database

By default the API uses a local SQLite file (`docai.db`), so it runs with no setup.
For MySQL, create an empty database and set `DATABASE_URL` before starting:

```sql
CREATE DATABASE docai CHARACTER SET utf8mb4;
```

```powershell
# Windows PowerShell
$env:DATABASE_URL = "mysql+pymysql://user:password@localhost:3306/docai"
uvicorn api.main:app --reload
```

The tables are created on start. The connection string is never stored in the code.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./docai.db` | Database connection |
| `MODEL_PATH` | `models/transfer_model_phase25.keras` | CNN model file |
| `UPLOAD_DIR` | `uploads/` | Where uploaded files are kept |
| `POPPLER_PATH`, `TESSERACT_CMD` | auto | See [development guide](development.md) |

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/identify` | Only ask the model what kind of document a file is. Saves nothing. The web app calls it first, to show the type right after the Identify step |
| POST | `/process` | Upload a file (`file`, optional `uploaded_by`, optional `document_type`) |
| GET | `/documents` | List documents; filters `status`, `document_type`, `limit`, `offset` |
| GET | `/documents/{id}` | One document with all fields |
| GET | `/documents/{id}/history` | Audit log of the document |
| PATCH | `/documents/{id}` | Correct fields: `{"fields": {...}, "changed_by": "name"}` |
| POST | `/documents/{id}/approve` | Mark as checked: `{"approved_by": "name"}` |
| POST | `/documents/{id}/reprocess` | Read the saved file again, optionally with a chosen type: `{"document_type": "resume", "changed_by": "name"}`. Corrections made by hand are replaced and the document goes back to the review queue |
| DELETE | `/documents/{id}` | Remove a document for good: its row, its history lines and the saved file. There is no undo |
| GET | `/review-queue` | Documents that are not `success` and not yet approved |
| GET | `/documents/{id}/file` | The original uploaded file (used by the web app) |
| GET | `/stats` | Counts for the dashboard: totals, per type, waiting for a check |
| GET | `/health` | API, database and model-file status |

```bash
curl -F "file=@invoice.pdf" -F "uploaded_by=asha" http://127.0.0.1:8000/process
curl http://127.0.0.1:8000/review-queue
curl -X PATCH http://127.0.0.1:8000/documents/1 \
     -H "Content-Type: application/json" \
     -d '{"fields": {"gstin": "07BNDCS7688P1ZK"}, "changed_by": "asha"}'
```

## Behaviour worth knowing

- **Duplicates:** the same file (same SHA-256) uploaded again returns the saved result with `already_uploaded: true`; it is not processed twice.
- **File checks:** only PDF, PNG, JPG up to 10 MB; the first bytes must match the file type, so a renamed text file is refused.
- **Edits:** only fields the document already has can be edited; an unknown field gives 400. Saving the same value writes no audit line.
- **Aadhaar:** numbers are masked on extraction, and a full 12-digit number typed into an ID card is masked again before saving.
- **Mismatch warning:** if the CNN's answer disagrees with what the text looks like, a `classifier_text_mismatch` warning is added and the document goes to review.

## Limitations

- The web app does not draw a box on the original where a detail was found, because the API does not return coordinates yet.
- No login yet. `uploaded_by` and `changed_by` are free text, so they are not proof of identity. Roles and sign-in are the next step.
- Processing is synchronous: one upload takes about 3–13 seconds. A job queue is planned.
- The classifier was trained on its own dataset. On documents from a different generator it was much weaker (5 of 15 correct in a quick check), and the mismatch warning caught every wrong one. Real-scan accuracy is not yet measured.

## Tests

```bash
python -m pytest api/tests -q
```

The tests replace the CNN and OCR with small fake functions and use an in-memory database, so they need no model, Tesseract or MySQL.
