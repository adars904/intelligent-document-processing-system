"""Settings for the API.

Every value can be changed with an environment variable, so nothing secret
(like a database password) ever has to be written in the code.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./docai.db")

MODEL_PATH = os.environ.get("MODEL_PATH", str(REPO_ROOT / "models" / "transfer_model_phase25.keras"))
CLASS_INDICES_PATH = REPO_ROOT / "data" / "class_indices.json"
IMAGE_SIZE = 320   # the model was trained on 320 x 320 pictures

EXTRACTION_DIR = REPO_ROOT / "extraction"

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(REPO_ROOT / "uploads")))

MAX_FILE_MB = 10
ALLOWED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg"]

DOCUMENT_TYPES = ["invoice", "form", "resume", "id_card", "certificate"]

FRONTEND_DIR = REPO_ROOT / "frontend"

# A public demo shows a notice at the top of every page.  Switch it on with DEMO_MODE=1
DEMO_MODE = os.environ.get("DEMO_MODE", "0") == "1"

SESSION_COOKIE = "docai_session"
SESSION_DAYS = 7
MIN_PASSWORD_LENGTH = 8
MAX_FAILED_LOGINS = 5          # wrong passwords allowed ...
FAILED_LOGIN_MINUTES = 10      # ... within this many minutes, then the account waits
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"   # set to 1 once the site runs on https
