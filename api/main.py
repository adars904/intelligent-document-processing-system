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

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import auth, classifier, config, service
from api.database import create_tables, get_db
from api.models import Document, User
from api.schemas import (AuditOut, Credentials, DocumentList, DocumentOut, EditRequest,
                         IdentifyResult, ReprocessRequest, UploadResult, UserOut)


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: make sure the tables exist."""
    create_tables()
    yield


app = FastAPI(title="Document AI API", version="0.1.0", lifespan=lifespan)


def get_document_or_404(db, document_id, user):
    """Find one of this user's documents by id, or answer 'not found'.

    A document that belongs to somebody else also gets 'not found', so nobody
    can even learn that it exists.
    """
    document = db.query(Document).filter(Document.id == document_id, Document.owner_id == user.id).first()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


def users_documents(db, user):
    """A database query that finds only this user's documents."""
    return db.query(Document).filter(Document.owner_id == user.id)


def give_login_cookie(response, token):
    """Put the login code into the browser. JavaScript on the page cannot read it (httponly)."""
    response.set_cookie(
        key=config.SESSION_COOKIE,
        value=token,
        max_age=config.SESSION_DAYS * 24 * 60 * 60,
        httponly=True,
        samesite="lax",
        secure=config.COOKIE_SECURE,
    )


@app.post("/auth/signup", response_model=UserOut)
def sign_up(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    """Make a new account and sign in straight away."""
    try:
        user = auth.create_user(db, credentials.username, credentials.password)
    except auth.SignUpError as error:
        raise HTTPException(status_code=400, detail=str(error))

    give_login_cookie(response, auth.start_session(db, user))
    return user


@app.post("/auth/login", response_model=UserOut)
def log_in(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    """Sign in with a username and password."""
    user = auth.check_login(db, credentials.username, credentials.password)
    give_login_cookie(response, auth.start_session(db, user))
    return user


@app.post("/auth/logout")
def log_out(request: Request, response: Response, db: Session = Depends(get_db)):
    """Sign out. This works even if the person was not signed in."""
    auth.end_session(db, request.cookies.get(config.SESSION_COOKIE))
    response.delete_cookie(config.SESSION_COOKIE)
    return {"signed_out": True}


@app.get("/auth/me", response_model=UserOut)
def who_am_i(user: User = Depends(auth.get_current_user)):
    """Who is signed in? The web page asks this when it opens. Answers 401 if nobody is."""
    return user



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



@app.post("/process", response_model=UploadResult)
def process(
    file: UploadFile = File(...),
    document_type: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(auth.get_current_user),
):
    """Upload a file. It is classified, read, extracted and saved.

    document_type is optional. Leave it empty to let the CNN decide.
    """
    if document_type is not None and document_type not in config.DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail="document_type must be one of: " + ", ".join(config.DOCUMENT_TYPES))

    file_bytes = file.file.read()

    try:
        document, already_uploaded = service.process_upload(
            db, file.filename or "upload", file_bytes, user, document_type
        )
    except service.UploadError as error:
        raise HTTPException(status_code=400, detail=str(error))

    reply = UploadResult.model_validate(document)
    reply.already_uploaded = already_uploaded
    return reply


@app.post("/identify", response_model=IdentifyResult)
def identify(file: UploadFile = File(...), user: User = Depends(auth.get_current_user)):
    """Ask the model what kind of document this is. Nothing is saved."""
    file_bytes = file.file.read()
    try:
        return service.identify_upload(file.filename or "upload", file_bytes)
    except service.UploadError as error:
        raise HTTPException(status_code=400, detail=str(error))



@app.get("/documents", response_model=DocumentList)
def list_documents(
    status: Optional[str] = Query(None, description="success, needs_review or failed"),
    document_type: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(auth.get_current_user),
):
    """List your documents, newest first. Use status and document_type to filter."""
    query = users_documents(db, user)
    if status is not None:
        query = query.filter(Document.status == status)
    if document_type is not None:
        query = query.filter(Document.document_type == document_type)

    total = query.count()
    documents = query.order_by(Document.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "items": documents}


@app.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """One document with all its extracted fields."""
    return get_document_or_404(db, document_id, user)


@app.get("/documents/{document_id}/file")
def get_document_file(document_id: int, db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """The original uploaded file, so a reviewer can see it next to the extracted fields."""
    document = get_document_or_404(db, document_id, user)
    if not os.path.exists(document.file_path):
        raise HTTPException(status_code=404, detail="The original file is no longer on disk.")
    return FileResponse(document.file_path)


@app.get("/documents/{document_id}/history", response_model=list[AuditOut])
def get_document_history(document_id: int, db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """Every change made to this document: who, what, old value, new value."""
    get_document_or_404(db, document_id, user)
    return service.get_history(db, document_id)


@app.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """Remove one of your documents for good: its details, its history and the saved file."""
    document = get_document_or_404(db, document_id, user)
    service.delete_document(db, document)
    return {"deleted": document_id}



def count_waiting(db, user, document_type=None):
    """How many of your documents wait for a check. Optionally only one document type."""
    query = users_documents(db, user).filter(Document.status != "success", Document.reviewed == False)  # noqa: E712
    if document_type is not None:
        query = query.filter(Document.document_type == document_type)
    return query.count()


@app.get("/stats")
def get_stats(db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """Counts of your documents used by the dashboard: totals, per document type, and how many need a check."""
    total = users_documents(db, user).count()
    needs_check = count_waiting(db, user)

    by_type = {}
    needs_check_by_type = {}
    for document_type in config.DOCUMENT_TYPES:
        by_type[document_type] = users_documents(db, user).filter(Document.document_type == document_type).count()
        needs_check_by_type[document_type] = count_waiting(db, user, document_type)

    return {
        "total": total,
        "ready": total - needs_check,
        "needs_check": needs_check,
        "by_type": by_type,
        "needs_check_by_type": needs_check_by_type,
    }



@app.get("/review-queue", response_model=DocumentList)
def review_queue(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(auth.get_current_user),
):
    """Your documents waiting for a check: not 'success' and not yet approved."""
    query = users_documents(db, user).filter(Document.status != "success", Document.reviewed == False)  # noqa: E712
    total = query.count()
    documents = query.order_by(Document.id).offset(offset).limit(limit).all()   # oldest first
    return {"total": total, "items": documents}


@app.patch("/documents/{document_id}", response_model=DocumentOut)
def edit_document(document_id: int, request: EditRequest, db: Session = Depends(get_db),
                  user: User = Depends(auth.get_current_user)):
    """Correct one or more fields. Each change is written to the audit log."""
    document = get_document_or_404(db, document_id, user)
    try:
        return service.edit_document(db, document, request.fields, user.username)
    except service.EditError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/documents/{document_id}/approve", response_model=DocumentOut)
def approve_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(auth.get_current_user)):
    """The person confirms the document is correct. It leaves the review queue."""
    document = get_document_or_404(db, document_id, user)
    return service.approve_document(db, document, user.username)



PAGE_VERSION = "20261213"


@app.get("/app-info")
def app_info():
    """Small facts the web page needs, for example whether to show the demo notice."""
    return {"demo_mode": config.DEMO_MODE}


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


if config.FRONTEND_DIR.exists():
    app.mount("/app", FreshStaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")


@app.post("/documents/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_document(document_id: int, request: ReprocessRequest, db: Session = Depends(get_db),
                       user: User = Depends(auth.get_current_user)):
    """Read the saved file again. Use it when the type was wrong or nothing was found."""
    document = get_document_or_404(db, document_id, user)

    if request.document_type is not None and request.document_type not in config.DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail="document_type must be one of: " + ", ".join(config.DOCUMENT_TYPES))

    try:
        return service.reprocess_document(db, document, request.document_type, user.username)
    except service.EditError as error:
        raise HTTPException(status_code=400, detail=str(error))
