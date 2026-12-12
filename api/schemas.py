"""The shapes of the data going in and out of the API.

FastAPI uses these classes to check incoming data and to build the JSON replies
(and the automatic documentation page at /docs).
"""
from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    """A document as the API shows it. The file path on the server is not shown."""

    model_config = ConfigDict(from_attributes=True)   # allows building it from a database row

    id: int
    filename: str
    document_type: Optional[str]
    status: str
    reviewed: bool
    fields: dict
    warnings: list
    missing_required_fields: list
    ocr_confidence: Optional[float]
    ocr_agreement: Optional[float]
    classifier_label: Optional[str]
    classifier_confidence: Optional[float]
    uploaded_by: Optional[str]
    created_at: datetime
    updated_at: datetime


class Credentials(BaseModel):
    """Body of sign-up and login."""

    username: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str


class UploadResult(DocumentOut):
    """What POST /process returns: the document, plus a flag for repeat uploads."""

    already_uploaded: bool = False


class DocumentList(BaseModel):
    total: int
    items: List[DocumentOut]


class EditRequest(BaseModel):
    """Body of PATCH /documents/{id}: the fields to change. Who changes them is the signed-in user."""

    fields: dict


class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    action: str
    field_name: Optional[str]
    old_value: Any
    new_value: Any
    changed_by: Optional[str]
    created_at: datetime


class ReprocessRequest(BaseModel):
    document_type: Optional[str] = None     # leave empty to let the model decide again


class IdentifyResult(BaseModel):
    document_type: Optional[str] = None     # None when the model could not answer
    confidence: Optional[float] = None      # between 0 and 1
    note: Optional[str] = None
