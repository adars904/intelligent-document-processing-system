# Field extraction — Phase 4

Design, schemas, results and failure modes of the extraction layer. Part of the [Document AI System](../README.md).

**Goal:** turn OCR text into a **fixed set of fields per document class**, and say how much each result can be trusted.

Phase 3 produced text. Phase 4 decides what the text *means* (which number is the total, which line is the name) and
attaches checks so wrong values are caught instead of passed on silently.

### What was built

```
extraction/
├── docai_common.py           shared OCR wrapper (2 passes), label/value parser, Verhoeff checksum, unified result
├── invoice_extractor.py      GST and generic invoices
├── resume_extractor.py       single/two-column resumes, section detection
├── id_card_extractor.py      aadhaar | employee | student | company | other
├── certificate_extractor.py  10th/12th marksheet | degree certificate | marksheet | other
├── form_extractor.py         generic key/value pairs + text checkboxes
├── router.py                 process_document(file, predicted_class)
└── tests/test_extractors.py  12 text-level tests (no OCR needed)
evaluation/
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

All test documents were **generated** by `evaluation/gen_testdata.py` (several layouts per class, three quality levels:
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
| 8 — Testing / golden set | `extraction/tests/` and `evaluation/` are the starting point; replace synthetic documents with real ones |
| 9 — Integration | call the CNN, pass its class to `process_document`; add the async job queue |
