# OCR — Phase 3

Notes and experiments behind the OCR layer. Part of the [Document AI System](../README.md).

**Goal:** Convert document images and PDF pages into OCR text, inspect detected words and their positions/confidence, and prepare the text for downstream field extraction.

**Stack:** OpenCV → Tesseract (`pytesseract`) → `pdf2image` + Poppler for PDF conversion.

**Learning notebook:** `notebooks/ocr_learn_from_sketch.ipynb`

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
