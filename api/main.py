"""The Document AI web API.

Run it from the repository folder with:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

The endpoints are ordinary functions. FastAPI runs each of them in its own
thread, so a slow OCR job does not block other requests.
"""
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import classifier, config, service
from api.database import create_tables, get_db
from api.models import Document
from api.schemas import (ApproveRequest, AuditOut, DocumentList, DocumentOut,
                         EditRequest, IdentifyResult, ReprocessRequest, UploadResult)


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: make sure the tables exist."""
    create_tables()
    yield


app = FastAPI(title="Document AI API", version="0.1.0", lifespan=lifespan)


def get_document_or_404(db, document_id):
    """Find a document by id, or answer 'not found'."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


# ---------------------------------------------------------------- health

@app.get("/health")
def health(db: Session = Depends(get_db)):
    """Is the API running, can it reach the database, and is the model file there?"""
    try:
        db.execute(text("SELECT 1"))
        database_ok = True
    except Exception:
        database_ok = False

    return {
        "status": "ok" if database_ok else "database_unreachable",
        "database_ok": database_ok,
        "model_found": classifier.model_exists(),
    }


# ---------------------------------------------------------------- upload and process

@app.post("/process", response_model=UploadResult)
def process(
    file: UploadFile = File(...),
    uploaded_by: str = Form("unknown"),
    document_type: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """Upload a file. It is classified, read, extracted and saved.

    document_type is optional. Leave it empty to let the CNN decide.
    """
    if document_type is not None and document_type not in config.DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail="document_type must be one of: " + ", ".join(config.DOCUMENT_TYPES))

    file_bytes = file.file.read()

    try:
        document, already_uploaded = service.process_upload(
            db, file.filename or "upload", file_bytes, uploaded_by, document_type
        )
    except service.UploadError as error:
        raise HTTPException(status_code=400, detail=str(error))

    reply = UploadResult.model_validate(document)
    reply.already_uploaded = already_uploaded
    return reply


@app.post("/identify", response_model=IdentifyResult)
def identify(file: UploadFile = File(...)):
    """Ask the model what kind of document this is. Nothing is saved."""
    file_bytes = file.file.read()
    try:
        return service.identify_upload(file.filename or "upload", file_bytes)
    except service.UploadError as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------------------------- reading documents

@app.get("/documents", response_model=DocumentList)
def list_documents(
    status: Optional[str] = Query(None, description="success, needs_review or failed"),
    document_type: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """List documents, newest first. Use status and document_type to filter."""
    query = db.query(Document)
    if status is not None:
        query = query.filter(Document.status == status)
    if document_type is not None:
        query = query.filter(Document.document_type == document_type)

    total = query.count()
    documents = query.order_by(Document.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "items": documents}


@app.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, db: Session = Depends(get_db)):
    """One document with all its extracted fields."""
    return get_document_or_404(db, document_id)


@app.get("/documents/{document_id}/file")
def get_document_file(document_id: int, db: Session = Depends(get_db)):
    """The original uploaded file, so a reviewer can see it next to the extracted fields."""
    document = get_document_or_404(db, document_id)
    if not os.path.exists(document.file_path):
        raise HTTPException(status_code=404, detail="The original file is no longer on disk.")
    return FileResponse(document.file_path)


@app.get("/documents/{document_id}/history", response_model=list[AuditOut])
def get_document_history(document_id: int, db: Session = Depends(get_db)):
    """Every change made to this document: who, what, old value, new value."""
    get_document_or_404(db, document_id)
    return service.get_history(db, document_id)


@app.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    """Remove a document for good: its details, its history and the saved file."""
    document = get_document_or_404(db, document_id)
    service.delete_document(db, document)
    return {"deleted": document_id}


# ---------------------------------------------------------------- numbers for the dashboard

def count_waiting(db, document_type=None):
    """How many documents wait for a person. Optionally only one document type."""
    query = db.query(Document).filter(Document.status != "success", Document.reviewed == False)  # noqa: E712
    if document_type is not None:
        query = query.filter(Document.document_type == document_type)
    return query.count()


@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    """Counts used by the dashboard: totals, per document type, and how many need a check."""
    total = db.query(Document).count()
    needs_check = count_waiting(db)

    by_type = {}
    needs_check_by_type = {}
    for document_type in config.DOCUMENT_TYPES:
        by_type[document_type] = db.query(Document).filter(Document.document_type == document_type).count()
        needs_check_by_type[document_type] = count_waiting(db, document_type)

    return {
        "total": total,
        "ready": total - needs_check,
        "needs_check": needs_check,
        "by_type": by_type,
        "needs_check_by_type": needs_check_by_type,
    }


# ---------------------------------------------------------------- checking by a person

@app.get("/review-queue", response_model=DocumentList)
def review_queue(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """Documents waiting for a person: not 'success' and not yet approved."""
    query = db.query(Document).filter(Document.status != "success", Document.reviewed == False)  # noqa: E712
    total = query.count()
    documents = query.order_by(Document.id).offset(offset).limit(limit).all()   # oldest first
    return {"total": total, "items": documents}


@app.patch("/documents/{document_id}", response_model=DocumentOut)
def edit_document(document_id: int, request: EditRequest, db: Session = Depends(get_db)):
    """Correct one or more fields. Each change is written to the audit log."""
    document = get_document_or_404(db, document_id)
    try:
        return service.edit_document(db, document, request.fields, request.changed_by)
    except service.EditError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/documents/{document_id}/approve", response_model=DocumentOut)
def approve_document(document_id: int, request: ApproveRequest, db: Session = Depends(get_db)):
    """A person confirms the document is correct. It leaves the review queue."""
    document = get_document_or_404(db, document_id)
    return service.approve_document(db, document, request.approved_by)


# ---------------------------------------------------------------- the web page

# Change this text when the web page files change. The browser treats a new address as a new file,
# so it can never keep showing an old copy of the page.
PAGE_VERSION = "20261212"


@app.get("/", include_in_schema=False)
def home():
    """Opening the plain address sends the person to the web page."""
    return RedirectResponse(url="/app/?v=" + PAGE_VERSION)


class FreshStaticFiles(StaticFiles):
    """Serves the web page files and tells the browser to check for a newer copy every time."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


# The web page (HTML, CSS and JavaScript) lives in the frontend/ folder.
# It is added last so it never hides the API paths above.
if config.FRONTEND_DIR.exists():
    app.mount("/app", FreshStaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")


@app.post("/documents/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_document(document_id: int, request: ReprocessRequest, db: Session = Depends(get_db)):
    """Read the saved file again. Use it when the type was wrong or nothing was found."""
    document = get_document_or_404(db, document_id)

    if request.document_type is not None and request.document_type not in config.DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail="document_type must be one of: " + ", ".join(config.DOCUMENT_TYPES))

    try:
        return service.reprocess_document(db, document, request.document_type, request.changed_by)
    except service.EditError as error:
        raise HTTPException(status_code=400, detail=str(error))
