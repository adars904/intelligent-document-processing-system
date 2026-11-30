# Phase 4 — Extraction (all 5 classes)

One OCR core, one result shape, one extractor per class, one router.

```
doc_ai_extraction/extraction/
  docai_common.py          shared: OCR wrapper, label/value parser, Verhoeff, unified result, 2nd-pass cross-check
  invoice_extractor.py     (existing)  GST / generic invoices
  resume_extractor.py      (existing, small fixes: email repair + checks)
  id_card_extractor.py     NEW  aadhaar | employee | student | company | other
  certificate_extractor.py NEW  10th / 12th marksheet | degree certificate | marksheet | other
  form_extractor.py        NEW  generic key-value + checkboxes
  router.py                NEW  process_document(file, predicted_class=<CNN output>)
  tests/test_extractors.py NEW  12 text-level tests (no OCR needed)
doc_ai_extraction/eval/  gen_testdata.py (synthetic documents + ground truth), evaluate.py (field-level scoring)
```

```python
from router import process_document
result = process_document("scan.pdf", predicted_class="invoice")   # class from the CNN
# result: document_type, extraction_status (success|needs_review|failed), fields, field_details,
#         missing_required_fields, warnings, ocr_confidence, ocr_agreement
```

## Fixed schemas
| Class | Fields |
|---|---|
| id_card | id_type, name, id_number, dob, gender, address, phone, email, organization, designation_or_course, department, blood_group, valid_until (Aadhaar numbers masked `XXXX XXXX 1234` by default, Verhoeff-validated) |
| certificate | certificate_type, holder_name, father_name, mother_name, institution_or_board, exam_or_degree, roll_number, registration_number, year_of_passing, marks_obtained, total_marks, percentage, cgpa, result, division_or_grade, issue_date, subjects[] |
| form | form_title, key_values[{label,key,value,type,normalized,verified}], checkboxes[], emails[], phones[], dates[], filled_count, empty_count |
| invoice / resume | unchanged |
| anything else | router returns `needs_review` + raw OCR text (no invented schema) |

## How wrong values are caught (human-review signals)
1. Checksums: Aadhaar (Verhoeff), GSTIN, PAN; marks arithmetic (subjects sum = total, % = obtained/total); subtotal + tax = total.
2. **Second OCR pass** with different preprocessing: a value is flagged when pass 2 prints something similar-but-different.
3. Per-word Tesseract confidence for each extracted value.
4. **Document stability** (`ocr_agreement`): if < 0.86 of words are confirmed by the 2nd pass, the whole document goes to review.
5. CNN label is cross-checked against keywords in the OCR text (`classifier_text_mismatch`).
6. Repairs are checksum-guided and always reported (GSTIN check character, Aadhaar `$`→5, label typos `Oue Date`).

## Results — 50 documents never seen during development (synthetic, new seed)
10 per class: 20 clean, 15 mild scan noise, 15 heavily degraded.

| | Result |
|---|---|
| Field accuracy (393 / 439 fields) | **89.5 %** |
| Documents with every field correct | **28 / 50 = 56 %** (clean 15/20, mild 12/15, heavily degraded 1/15) |
| Documents auto-accepted (`success`) | 27 |
| …of which contained a wrong value | **2 / 27 (7 %)** |
| Wrong documents sent to human review | 20 / 22 |
| Correct documents auto-accepted | 25 / 28 |

| Class | Field acc. | Fully correct docs | Wrong-but-"success" |
|---|---|---|---|
| id_card | 95.9 % | 7/10 | 1/6 |
| form | 93.7 % | 6/10 | 1/7 |
| invoice | 89.4 % | 5/10 | 0/5 |
| certificate | 88.8 % | 4/10 | 0/4 |
| resume | 75.7 % | 6/10 | 0/5 |

Earlier development sets (120 docs, tuned on): 88.9 % field accuracy; baseline before fixes 84.5 %.

**Read these honestly.** The documents are synthetic and the generator was written by the same person as the extractors, so real scans will score lower. The numbers show the pipeline works and that the review safety-net behaves; they do NOT prove real-world accuracy. Re-measure on real scans before quoting them.

## Known Failure Modes (for the Phase 8 doc)
- **Heavily degraded scans** (blur + low resolution + noise + skew): ~7 % fully correct. OCR drops whole label lines or single characters. The system now sends almost all of these to review rather than guessing.
- **Single-character OCR substitutions inside numbers/names** (`I`/`l`, `5`/`3`, `rohan`/`tohan`) can still pass if both OCR passes make the same mistake. Subject-marks digits in marksheets were misread on 3/4 clean test certificates (caught by the subject-sum check).
- **Labels not read at all** (hard scans): fields come back null; optional fields do not block `success` (e.g. blood group, organisation).
- **Coloured header text** (organisation on a blue band): improved by dark-region inversion, still garbled sometimes; flagged `organization_text_looks_garbled`.
- **Forms**: only text check-boxes (`[X]`, `☑`) are detected, not drawn boxes; label→value pairing needs a colon, a dotted leader or a wide gap.
- **Resume**: layout-dependent; email slips repaired only against the person's own name.
- **Only English** was tested (Hindi pack exists in Tesseract; not wired in).
- Document types outside the five classes are not extracted (router → review).

## Run
```bash
pip install -r requirements.txt        # + tesseract-ocr, poppler
cd doc_ai_extraction/extraction && python -m pytest tests -q && cd ../..
python doc_ai_extraction/eval/gen_testdata.py out 0 my-seed 4,3,3 && python doc_ai_extraction/eval/evaluate.py out
```
