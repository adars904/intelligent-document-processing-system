"""The database tables.

users      - one row per person who can sign in.
sessions   - one row for every signed-in browser (the login lasts a few days).
documents  - one row per uploaded document, with the extracted fields. Each belongs to one user.
audit_log  - one row for every change (who changed what, old value, new value).
"""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String

from api.database import Base


def current_time():
    """Now, in UTC. Used to fill created_at and updated_at."""
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(30), nullable=False, unique=True, index=True)
    password_hash = Column(String(200), nullable=False)     # salt and hash, never the password itself
    created_at = Column(DateTime, default=current_time)


class LoginSession(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False, unique=True, index=True)   # SHA-256 of the cookie value
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=current_time)


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)   # SHA-256 of the file

    document_type = Column(String(30))                # invoice, form, resume, id_card, certificate
    status = Column(String(20), nullable=False)       # success, needs_review or failed
    reviewed = Column(Boolean, nullable=False, default=False)   # True once a person approved it

    fields = Column(JSON, nullable=False)
    warnings = Column(JSON, nullable=False)
    missing_required_fields = Column(JSON, nullable=False)

    ocr_confidence = Column(Float)
    ocr_agreement = Column(Float)
    classifier_label = Column(String(30))             # what the CNN said (can be empty)
    classifier_confidence = Column(Float)

    uploaded_by = Column(String(100))
    owner_id = Column(Integer, ForeignKey("users.id"), index=True)   # who may see this document
    created_at = Column(DateTime, default=current_time)
    updated_at = Column(DateTime, default=current_time, onupdate=current_time)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False, index=True)
    action = Column(String(20), nullable=False)       # upload, edit or approve
    field_name = Column(String(100))                  # empty for upload and approve
    old_value = Column(JSON)
    new_value = Column(JSON)
    changed_by = Column(String(100))
    created_at = Column(DateTime, default=current_time)
