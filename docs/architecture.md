# Architecture

How a document moves through the Document AI System, and why each step exists.

```
 scan / PDF / photo
        │
        ▼
 ┌──────────────────┐   class + confidence
 │ 1. Classifier    │──────────────────────┐
 │ MobileNetV2 CNN  │                      │
 └──────────────────┘                      │
        │                                  ▼
        ▼                          ┌────────────────┐
 ┌──────────────────┐  text + word │ 3. Router      │  picks the extractor, cross-checks
 │ 2. OCR (2 passes)│─────boxes───▶│ (extraction/)  │  the CNN label against OCR keywords
 │ OpenCV+Tesseract │              └────────────────┘
 └──────────────────┘                      │
                                           ▼
                              ┌──────────────────────────┐
                              │ 4. Per-class extractor   │  fixed schema, label/value parsing,
                              │ invoice · resume · ID    │  checksums, arithmetic checks
                              │ certificate · form       │
                              └──────────────────────────┘
                                           │
                                           ▼
                    JSON result: fields + extraction_status
                    (success | needs_review | failed)
                                           │
                       planned ─▶  5. confidence score ─▶ 6. API + database ─▶ 7. review dashboard
```

## Components

| # | Component | Code | Responsibility |
|---|---|---|---|
| 1 | Classifier | `classifier/` | Predict one of 5 classes: invoice, form, resume, id_card, certificate |
| 2 | OCR | `extraction/docai_common.py` | Preprocess (orientation, denoise, deskew), run Tesseract twice with different settings, keep word boxes and confidence |
| 3 | Router | `extraction/router.py` | Choose the extractor; flag disagreement between the CNN label and the document text |
| 4 | Extractors | `extraction/*_extractor.py` | Turn text into a fixed set of fields per class and verify them |
| – | Evaluation | `evaluation/` | Generate documents with known answers and score extraction |

## Design principles

1. **A wrong answer is worse than no answer.** Every result carries `extraction_status`. Anything uncertain goes to human review instead of being passed on.
2. **Verify, don't trust.** OCR confidence alone is not proof. Values are checked with checksums (Aadhaar/Verhoeff, GSTIN, PAN), arithmetic (subtotal + tax = total, subject marks sum to total) and a second, independent OCR pass.
3. **One output shape for every class.** All extractors return the same envelope (`document_type`, `extraction_status`, `fields`, `field_details`, `warnings`, `ocr_confidence`, `ocr_agreement`), so the API and UI do not need per-class code.
4. **Fixed schemas.** Each class has a defined field list; a missing field is `null`, never invented.
5. **Sensitive data is masked by default.** Aadhaar numbers are returned as `XXXX XXXX 1234`.
6. **Measure honestly.** Results are reported on documents the code never saw during development, and clearly labelled as synthetic.

## What is not built yet

Confidence scoring that combines the CNN and extraction signals (Phase 5), the API and database (Phase 6), the review dashboard (Phase 7), and a golden test set of real scans (Phase 8). See the roadmap in the [README](../README.md#roadmap).
