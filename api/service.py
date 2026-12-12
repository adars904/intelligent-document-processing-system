"""The steps behind each API call.

main.py only receives requests and sends replies. The real work is done here,
in small functions that each do one thing.
"""
import hashlib
import os
import sys
import tempfile
from pathlib import Path

from api import config
from api.classifier import classify
from api.models import AuditLog, Document

# The extraction code is in the extraction/ folder and its files import each other
# by name, so we add that folder to Python's search path before importing it.
sys.path.insert(0, str(config.EXTRACTION_DIR))
from router import process_document  # noqa: E402


class UploadError(Exception):
    """The uploaded file cannot be accepted (wrong type, empty or too big)."""


class EditError(Exception):
    """The requested edit cannot be done (unknown field or nothing to change)."""


# ---------------------------------------------------------------- checking the upload

def get_extension(filename):
    """Return the file ending in lower case, for example '.pdf'. Empty if there is none."""
    name = filename.lower()
    dot_position = name.rfind(".")
    if dot_position == -1:
        return ""
    return name[dot_position:]


def file_looks_right(extension, file_bytes):
    """Check the first bytes of the file, so a renamed file (like a .txt called .pdf) is caught."""
    if extension == ".pdf":
        return file_bytes.startswith(b"%PDF")
    if extension == ".png":
        return file_bytes.startswith(b"\x89PNG")
    return file_bytes.startswith(b"\xff\xd8\xff")   # .jpg and .jpeg


def check_upload(filename, file_bytes):
    """Raise UploadError if the file is not acceptable. Otherwise return its extension."""
    extension = get_extension(filename)
    if extension not in config.ALLOWED_EXTENSIONS:
        raise UploadError("Only PDF, PNG and JPG files are accepted.")

    if len(file_bytes) == 0:
        raise UploadError("The file is empty.")

    max_bytes = config.MAX_FILE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise UploadError("The file is bigger than " + str(config.MAX_FILE_MB) + " MB.")

    if not file_looks_right(extension, file_bytes):
        raise UploadError("The file content does not match its type.")

    return extension


# ---------------------------------------------------------------- saving the file

def make_hash(file_bytes):
    """A fingerprint of the file. The same file always gives the same text."""
    return hashlib.sha256(file_bytes).hexdigest()


def save_file(file_bytes, file_hash, extension):
    """Save the upload to the uploads folder and return its path.

    The file is named after its fingerprint, never after the name the user
    sent, so a strange file name can never write anywhere else.
    """
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOAD_DIR / (file_hash + extension)
    path.write_bytes(file_bytes)
    return path


def find_duplicate(db, file_hash):
    """Return the document with this fingerprint, or None if it was never uploaded."""
    return db.query(Document).filter(Document.file_hash == file_hash).first()


# ---------------------------------------------------------------- audit log

def add_audit(db, document_id, action, field_name, old_value, new_value, changed_by):
    """Add one line to the audit log. The caller saves it with db.commit()."""
    entry = AuditLog(
        document_id=document_id,
        action=action,
        field_name=field_name,
        old_value=old_value,
        new_value=new_value,
        changed_by=changed_by,
    )
    db.add(entry)


def get_history(db, document_id):
    """All audit lines of one document, oldest first."""
    return db.query(AuditLog).filter(AuditLog.document_id == document_id).order_by(AuditLog.id).all()


# ---------------------------------------------------------------- identify only

def identify_upload(filename, file_bytes):
    """Only ask the model what kind of document this is. Nothing is saved.

    The web app calls this first, so it can show the type right after the
    'Identify' step, and calls /process afterwards for the full reading.
    """
    extension = check_upload(filename, file_bytes)

    # Work on a temporary copy that is deleted at the end.
    handle, temp_path = tempfile.mkstemp(suffix=extension)
    try:
        with os.fdopen(handle, "wb") as temp_file:
            temp_file.write(file_bytes)

        try:
            label, confidence = classify(temp_path)
        except Exception as error:
            first_line = str(error).strip().split("\n")[0]
            return {"document_type": None, "confidence": None,
                    "note": "The type model could not run: " + first_line[:150]}

        if label is None:
            return {"document_type": None, "confidence": None, "note": "The type model is not available."}
        return {"document_type": label, "confidence": confidence, "note": None}
    finally:
        os.remove(temp_path)


# ---------------------------------------------------------------- the main pipeline

def run_pipeline(path, filename, document_type):
    """Classify the document, then read it and extract its fields.

    If the caller already knows the type (document_type), the CNN is skipped.
    Returns a small dictionary with the extraction result and the CNN answer.
    """
    notes = []
    classifier_label = None
    classifier_confidence = None

    if document_type is None:
        try:
            classifier_label, classifier_confidence = classify(path)
        except Exception as error:
            # Keep the note short. The full error can be several screens long.
            first_line = str(error).strip().split("\n")[0]
            if len(first_line) > 150:
                first_line = first_line[:150] + "..."
            notes.append("classifier_failed: " + type(error).__name__ + ": " + first_line)
        predicted_class = classifier_label
    else:
        predicted_class = document_type

    # Aadhaar numbers are always masked in the result.
    result = process_document(str(path), predicted_class=predicted_class, filename=filename,
                              mask_aadhaar=True, classifier_confidence=classifier_confidence)

    return {
        "result": result,
        "classifier_label": classifier_label,
        "classifier_confidence": classifier_confidence,
        "notes": notes,
    }


def save_new_document(db, filename, path, file_hash, uploaded_by, outcome):
    """Turn the pipeline outcome into a database row and save it."""
    result = outcome["result"]
    warnings = list(result.get("warnings", [])) + outcome["notes"]

    document = Document(
        filename=filename,
        file_path=str(path),
        file_hash=file_hash,
        document_type=result.get("document_type"),
        status=result.get("extraction_status", "failed"),
        reviewed=False,
        fields=result.get("fields", {}),
        warnings=warnings,
        missing_required_fields=result.get("missing_required_fields", []),
        ocr_confidence=result.get("ocr_confidence"),
        ocr_agreement=result.get("ocr_agreement"),
        classifier_label=outcome["classifier_label"],
        classifier_confidence=outcome["classifier_confidence"],
        uploaded_by=uploaded_by,
    )
    db.add(document)
    db.flush()   # gives the document its id, without finishing the save yet

    add_audit(db, document.id, "upload", None, None, None, uploaded_by)
    db.commit()
    db.refresh(document)
    return document


def process_upload(db, filename, file_bytes, uploaded_by, document_type=None):
    """The whole upload flow. Returns (document, already_uploaded)."""
    extension = check_upload(filename, file_bytes)

    # Same file uploaded before? Return the saved result instead of reading it again.
    file_hash = make_hash(file_bytes)
    existing = find_duplicate(db, file_hash)
    if existing is not None:
        return existing, True

    path = save_file(file_bytes, file_hash, extension)
    outcome = run_pipeline(path, filename, document_type)
    document = save_new_document(db, filename, path, file_hash, uploaded_by, outcome)
    return document, False


# ---------------------------------------------------------------- reading a document again

def reprocess_document(db, document, document_type, changed_by):
    """Run the pipeline again on the saved file, optionally with a type chosen by a person.

    document_type None means: let the model decide again.
    Corrections typed earlier are replaced by the new result, and the document
    goes back to 'not yet checked'.
    """
    path = Path(document.file_path)
    if not path.exists():
        raise EditError("The original file is no longer on the server, so it cannot be read again.")

    old_state = {"document_type": document.document_type, "status": document.status}

    outcome = run_pipeline(path, document.filename, document_type)
    result = outcome["result"]

    document.document_type = result.get("document_type")
    document.status = result.get("extraction_status", "failed")
    document.reviewed = False
    document.fields = result.get("fields", {})
    document.warnings = list(result.get("warnings", [])) + outcome["notes"]
    document.missing_required_fields = result.get("missing_required_fields", [])
    document.ocr_confidence = result.get("ocr_confidence")
    document.ocr_agreement = result.get("ocr_agreement")
    document.classifier_label = outcome["classifier_label"]
    document.classifier_confidence = outcome["classifier_confidence"]

    new_state = {"document_type": document.document_type, "status": document.status}
    add_audit(db, document.id, "reprocess", None, old_state, new_state, changed_by)
    db.commit()
    db.refresh(document)
    return document


# ---------------------------------------------------------------- editing and approving

def mask_aadhaar_number(text):
    """If the text is a 12-digit Aadhaar number, hide all but the last 4 digits."""
    digits = ""
    for character in text:
        if character.isdigit():
            digits = digits + character
    if len(digits) == 12:
        return "XXXX XXXX " + digits[8:]
    return text


def clean_value(document_type, field_name, value):
    """Small rules applied to a value typed by a person before it is saved."""
    if document_type == "id_card" and field_name == "id_number" and isinstance(value, str):
        return mask_aadhaar_number(value)
    return value


def edit_document(db, document, new_fields, changed_by):
    """Change some fields of a document and write one audit line for each change."""
    if len(new_fields) == 0:
        raise EditError("No fields were sent.")

    # Only fields the document already has can be edited.
    for field_name in new_fields:
        if field_name not in document.fields:
            raise EditError("'" + field_name + "' is not a field of this document.")

    # Work on a copy. Assigning a new dictionary at the end is how the
    # database notices that the JSON column has changed.
    updated_fields = dict(document.fields)
    something_changed = False

    for field_name, new_value in new_fields.items():
        new_value = clean_value(document.document_type, field_name, new_value)
        old_value = updated_fields[field_name]
        if new_value != old_value:
            updated_fields[field_name] = new_value
            add_audit(db, document.id, "edit", field_name, old_value, new_value, changed_by)
            something_changed = True

    if something_changed:
        document.fields = updated_fields

    db.commit()
    db.refresh(document)
    return document


def delete_document(db, document):
    """Remove a document completely: its history lines, its row, and the saved file.

    There is no undo. The history lines are removed too, because they belong to this document.
    """
    file_path = document.file_path
    document_id = document.id

    # 1. the history lines first (they point to the document)
    history_lines = db.query(AuditLog).filter(AuditLog.document_id == document_id).all()
    for line in history_lines:
        db.delete(line)

    # 2. the document itself
    db.delete(document)
    db.commit()

    # 3. the saved original file. A missing file is not a problem.
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass


def approve_document(db, document, approved_by):
    """Mark a document as checked by a person."""
    document.reviewed = True
    add_audit(db, document.id, "approve", None, None, None, approved_by)
    db.commit()
    db.refresh(document)
    return document
