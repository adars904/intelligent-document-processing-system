# Development guide

## Setup

```bash
git clone https://github.com/adars904/intelligent-document-processing-system.git
cd intelligent-document-processing-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow/Keras is only needed for the classifier; uncomment it in `requirements.txt` on a fresh machine.

Two programs cannot be installed with pip:

- **Tesseract OCR**
  - Linux / Colab: `apt-get install -y tesseract-ocr`
  - Windows: install the UB-Mannheim build, then set `TESSERACT_CMD` (for example `setx TESSERACT_CMD "C:\Program Files\Tesseract-OCR\tesseract.exe"`) if it is not found automatically.
- **Poppler** (only for PDF input)
  - Linux / Colab: `apt-get install -y poppler-utils`
  - Windows: unzip it and set `POPPLER_PATH` (for example `setx POPPLER_PATH "C:\poppler\Library\bin"`).

## Run the extraction layer

```bash
# Extract one document (class given by the CNN, or guessed from the text if omitted)
python extraction/router.py scan.pdf --cls invoice --no-raw

# Unit tests (text level, no OCR needed)
cd extraction && python -m pytest tests -q && cd ..
```

From Python:

```python
import sys; sys.path.insert(0, "extraction")
from router import process_document

result = process_document("scan.pdf", predicted_class="invoice")
print(result["extraction_status"], result["fields"])
```

## Evaluate extraction

```bash
# Generate documents with known answers: <out_dir> <per_level> <seed> <clean,mild,hard counts per class>
python evaluation/gen_testdata.py out 0 my-seed 4,3,3
# Score them
python evaluation/evaluate.py out
```

The committed results of the final 50-document run are in `evaluation/final50_results_summary.txt`.

## Train and evaluate the classifier

The scripts expect the dataset layout described in [dataset.md](dataset.md). The default paths in
`classifier/data_pipeline.py` (`/content/...`) match Google Colab; change `DATASET_ROOT` and `MANIFEST_PATH` for a local run.

```bash
# 1. Build the train/val/test manifest
python classifier/generate_manifest.py --dataset-root dataset --out data/manifest.csv

# 2. Train the current model (MobileNetV2, combined old + modern data)
python classifier/train_transfer_phase25.py

# 3. Evaluate
python classifier/evaluate.py --model transfer_model_phase25.keras --tag transfer_phase25
```

Earlier experiments (baseline CNN, class-weighted CNN, first transfer model) are kept in `classifier/experiments/` for reproducibility.

## Continuous integration

`.github/workflows/ci.yml` runs the extraction tests on every push and pull request.
