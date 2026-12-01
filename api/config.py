"""Settings for the API.

Every value can be changed with an environment variable, so nothing secret
(like a database password) ever has to be written in the code.
"""
import os
from pathlib import Path

# The folder that holds README.md, api/, extraction/, classifier/ ...
REPO_ROOT = Path(__file__).resolve().parent.parent

# Where the data is stored.
# Default is a small file called docai.db (SQLite), so the API runs with no setup.
# For MySQL set:  DATABASE_URL=mysql+pymysql://user:password@localhost:3306/docai
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./docai.db")

# The trained CNN model and its class names.
MODEL_PATH = os.environ.get("MODEL_PATH", str(REPO_ROOT / "models" / "transfer_model_phase25.keras"))
CLASS_INDICES_PATH = REPO_ROOT / "data" / "class_indices.json"
IMAGE_SIZE = 320   # the model was trained on 320 x 320 pictures

# The extraction code (OCR + field extraction) lives in this folder.
EXTRACTION_DIR = REPO_ROOT / "extraction"

# Uploaded files are saved here.
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(REPO_ROOT / "uploads")))

# Upload rules.
MAX_FILE_MB = 10
ALLOWED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg"]

# The five document types the system understands.
DOCUMENT_TYPES = ["invoice", "form", "resume", "id_card", "certificate"]

# The web page that talks to this API
FRONTEND_DIR = REPO_ROOT / "frontend"
