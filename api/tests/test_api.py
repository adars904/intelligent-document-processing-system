"""Tests for the API.

The slow parts (the CNN and the OCR) are replaced by tiny fake functions, so
these tests run in a second and need no model, no Tesseract and no MySQL.
The database is a throw-away SQLite database that lives only in memory.
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api import config, service
from api.database import Base, get_db
from api.main import app


# ---------------------------------------------------------------- fake pieces

def fake_classify(path):
    """Pretend the CNN looked at the picture and said 'invoice'."""
    return "invoice", 0.93


def fake_process_document(path, predicted_class=None, filename=None, mask_aadhaar=True, classifier_confidence=None):
    """Pretend the OCR and extraction ran. Returns a result like the real one."""
    if predicted_class == "id_card":
        fields = {"name": "Isha Kulkarni", "id_number": "XXXX XXXX 6599"}
        return {"document_type": "id_card", "extraction_status": "success", "fields": fields,
                "warnings": [], "missing_required_fields": [], "ocr_confidence": 96.0, "ocr_agreement": 0.99}

    fields = {"invoice_number": "INV-1", "gstin": "07BNDCS7688P1ZK", "total": 1000.0}
    return {"document_type": "invoice", "extraction_status": "needs_review", "fields": fields,
            "warnings": ["gstin:ocr_disagreement"], "missing_required_fields": [],
            "ocr_confidence": 94.1, "ocr_agreement": 0.976}


def make_test_png(colour="white"):
    """A tiny but real PNG picture, as bytes. A different colour gives a different file."""
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), colour).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------- test setup

@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client wired to an in-memory database and the fake pipeline."""
    test_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine, autoflush=False)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(service, "classify", fake_classify)
    monkeypatch.setattr(service, "process_document", fake_process_document)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path)

    yield TestClient(app)

    app.dependency_overrides.clear()


def upload(client, colour="white", filename="invoice.png", **extra):
    """Helper: upload a small PNG and return the reply."""
    files = {"file": (filename, make_test_png(colour), "image/png")}
    return client.post("/process", files=files, data=extra)


# ---------------------------------------------------------------- tests

def test_health(client):
    reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["database_ok"] is True


def test_upload_returns_extracted_fields(client):
    reply = upload(client)
    assert reply.status_code == 200
    body = reply.json()
    assert body["document_type"] == "invoice"
    assert body["status"] == "needs_review"
    assert body["fields"]["gstin"] == "07BNDCS7688P1ZK"
    assert body["classifier_label"] == "invoice"
    assert body["already_uploaded"] is False


def test_same_file_twice_returns_the_saved_result(client):
    first = upload(client).json()
    second = upload(client).json()
    assert second["id"] == first["id"]
    assert second["already_uploaded"] is True
    assert client.get("/documents").json()["total"] == 1


def test_document_type_can_be_given_by_the_caller(client):
    body = upload(client, colour="red", document_type="id_card").json()
    assert body["document_type"] == "id_card"
    assert body["status"] == "success"


def test_wrong_document_type_is_rejected(client):
    reply = upload(client, document_type="contract")
    assert reply.status_code == 400


def test_wrong_file_type_is_rejected(client):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    reply = client.post("/process", files=files)
    assert reply.status_code == 400


def test_empty_file_is_rejected(client):
    files = {"file": ("empty.png", b"", "image/png")}
    reply = client.post("/process", files=files)
    assert reply.status_code == 400


def test_renamed_file_is_rejected(client):
    # A text file that was renamed to .png
    files = {"file": ("fake.png", b"this is not a picture", "image/png")}
    reply = client.post("/process", files=files)
    assert reply.status_code == 400


def test_list_and_filter_documents(client):
    upload(client, colour="white")                                    # needs_review
    upload(client, colour="red", document_type="id_card")             # success

    everything = client.get("/documents").json()
    assert everything["total"] == 2

    only_success = client.get("/documents", params={"status": "success"}).json()
    assert only_success["total"] == 1
    assert only_success["items"][0]["document_type"] == "id_card"


def test_get_one_document_and_missing_document(client):
    document_id = upload(client).json()["id"]
    assert client.get("/documents/" + str(document_id)).status_code == 200
    assert client.get("/documents/9999").status_code == 404


def test_edit_changes_field_and_writes_audit_log(client):
    document_id = upload(client).json()["id"]

    reply = client.patch(
        "/documents/" + str(document_id),
        json={"fields": {"gstin": "07BNDCS7688P1ZL"}, "changed_by": "reviewer1"},
    )
    assert reply.status_code == 200
    assert reply.json()["fields"]["gstin"] == "07BNDCS7688P1ZL"

    history = client.get("/documents/" + str(document_id) + "/history").json()
    assert history[0]["action"] == "upload"
    assert history[1]["action"] == "edit"
    assert history[1]["field_name"] == "gstin"
    assert history[1]["old_value"] == "07BNDCS7688P1ZK"
    assert history[1]["new_value"] == "07BNDCS7688P1ZL"
    assert history[1]["changed_by"] == "reviewer1"


def test_editing_with_the_same_value_writes_nothing(client):
    document_id = upload(client).json()["id"]
    client.patch("/documents/" + str(document_id), json={"fields": {"gstin": "07BNDCS7688P1ZK"}})
    history = client.get("/documents/" + str(document_id) + "/history").json()
    assert len(history) == 1   # only the upload line


def test_editing_an_unknown_field_is_rejected(client):
    document_id = upload(client).json()["id"]
    reply = client.patch("/documents/" + str(document_id), json={"fields": {"colour": "blue"}})
    assert reply.status_code == 400


def test_a_typed_aadhaar_number_is_masked(client):
    document_id = upload(client, colour="red", document_type="id_card").json()["id"]
    reply = client.patch(
        "/documents/" + str(document_id),
        json={"fields": {"id_number": "1234 5678 9012"}},
    )
    assert reply.json()["fields"]["id_number"] == "XXXX XXXX 9012"


def test_review_queue_and_approve(client):
    document_id = upload(client).json()["id"]                          # needs_review
    upload(client, colour="red", document_type="id_card")              # success, never queued

    queue = client.get("/review-queue").json()
    assert queue["total"] == 1
    assert queue["items"][0]["id"] == document_id

    approved = client.post("/documents/" + str(document_id) + "/approve", json={"approved_by": "reviewer1"})
    assert approved.status_code == 200
    assert approved.json()["reviewed"] is True

    assert client.get("/review-queue").json()["total"] == 0
    history = client.get("/documents/" + str(document_id) + "/history").json()
    assert history[-1]["action"] == "approve"


def test_original_file_can_be_downloaded(client):
    document_id = upload(client).json()["id"]
    reply = client.get("/documents/" + str(document_id) + "/file")
    assert reply.status_code == 200
    assert reply.content.startswith(b"\x89PNG")
    assert client.get("/documents/9999/file").status_code == 404


def test_home_page_redirects_to_the_web_page(client):
    reply = client.get("/", follow_redirects=False)
    assert reply.status_code in (302, 307)
    assert reply.headers["location"].startswith("/app/")


def test_stats_counts(client):
    empty = client.get("/stats").json()
    assert empty["total"] == 0

    upload(client, colour="white")                                    # needs_review
    upload(client, colour="red", document_type="id_card")             # success

    stats = client.get("/stats").json()
    assert stats["total"] == 2
    assert stats["needs_check"] == 1
    assert stats["ready"] == 1
    assert stats["by_type"]["invoice"] == 1
    assert stats["by_type"]["id_card"] == 1
    assert stats["needs_check_by_type"]["invoice"] == 1
    assert stats["needs_check_by_type"]["id_card"] == 0


def test_stats_ready_grows_after_approval(client):
    document_id = upload(client).json()["id"]
    client.post("/documents/" + str(document_id) + "/approve", json={"approved_by": "me"})
    stats = client.get("/stats").json()
    assert stats["needs_check"] == 0
    assert stats["ready"] == 1


def test_home_page_redirects_to_the_app(client):
    reply = client.get("/", follow_redirects=False)
    assert reply.status_code in (302, 307)
    assert reply.headers["location"].startswith("/app/")


def raising_classify(path):
    """Pretend the model failed with a very long error message, like the Keras one."""
    raise ValueError("model could not be deserialized. " + "very long text " * 200)


def test_a_long_classifier_error_is_stored_short(client, monkeypatch):
    monkeypatch.setattr(service, "classify", raising_classify)
    body = upload(client, colour="blue").json()
    notes = [w for w in body["warnings"] if w.startswith("classifier_failed")]
    assert len(notes) == 1
    assert len(notes[0]) < 250
    assert "ValueError" in notes[0]


def test_reprocess_with_a_chosen_type(client):
    first = upload(client).json()                                       # fake says: invoice, needs_review
    assert first["document_type"] == "invoice"

    reply = client.post("/documents/" + str(first["id"]) + "/reprocess",
                        json={"document_type": "id_card", "changed_by": "reviewer1"})
    assert reply.status_code == 200
    body = reply.json()
    assert body["document_type"] == "id_card"
    assert body["status"] == "success"
    assert body["fields"]["name"] == "Isha Kulkarni"
    assert body["reviewed"] is False

    history = client.get("/documents/" + str(first["id"]) + "/history").json()
    assert history[-1]["action"] == "reprocess"
    assert history[-1]["old_value"]["document_type"] == "invoice"
    assert history[-1]["new_value"]["document_type"] == "id_card"
    assert history[-1]["changed_by"] == "reviewer1"


def test_reprocess_puts_an_approved_document_back_in_the_queue(client):
    document_id = upload(client).json()["id"]
    client.post("/documents/" + str(document_id) + "/approve", json={"approved_by": "me"})
    assert client.get("/review-queue").json()["total"] == 0

    client.post("/documents/" + str(document_id) + "/reprocess", json={})
    assert client.get("/review-queue").json()["total"] == 1


def test_reprocess_with_a_wrong_type_is_rejected(client):
    document_id = upload(client).json()["id"]
    reply = client.post("/documents/" + str(document_id) + "/reprocess", json={"document_type": "contract"})
    assert reply.status_code == 400


def test_reprocess_when_the_saved_file_is_gone(client, tmp_path):
    document_id = upload(client).json()["id"]
    for saved in tmp_path.iterdir():
        saved.unlink()
    reply = client.post("/documents/" + str(document_id) + "/reprocess", json={})
    assert reply.status_code == 400


def test_reprocess_unknown_document(client):
    assert client.post("/documents/9999/reprocess", json={}).status_code == 404


def test_identify_returns_the_type_and_saves_nothing(client, tmp_path):
    files = {"file": ("anything.png", make_test_png("green"), "image/png")}
    reply = client.post("/identify", files=files)
    assert reply.status_code == 200
    body = reply.json()
    assert body["document_type"] == "invoice"
    assert body["confidence"] == 0.93
    assert client.get("/documents").json()["total"] == 0      # no document was stored
    assert list(tmp_path.iterdir()) == []                      # no file was kept


def test_identify_rejects_a_wrong_file(client):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    assert client.post("/identify", files=files).status_code == 400


def test_identify_when_the_model_fails_gives_no_type_and_a_short_note(client, monkeypatch):
    monkeypatch.setattr(service, "classify", raising_classify)
    files = {"file": ("a.png", make_test_png("pink"), "image/png")}
    body = client.post("/identify", files=files).json()
    assert body["document_type"] is None
    assert len(body["note"]) < 250


# ---------------------------------------------------------------- deleting

def test_delete_removes_the_document_its_history_and_its_file(client):
    first = upload(client).json()
    document_id = first["id"]
    client.patch("/documents/" + str(document_id), json={"fields": {"gstin": "07BNDCS7688P1ZK"}, "changed_by": "reviewer1"})
    file_path = service.config.UPLOAD_DIR
    saved_files_before = len(list(file_path.iterdir()))
    assert saved_files_before == 1

    reply = client.delete("/documents/" + str(document_id))
    assert reply.status_code == 200
    assert reply.json() == {"deleted": document_id}

    assert client.get("/documents/" + str(document_id)).status_code == 404
    assert client.get("/documents/" + str(document_id) + "/history").status_code == 404
    assert client.get("/documents").json()["total"] == 0
    assert len(list(file_path.iterdir())) == 0


def test_delete_an_unknown_document_gives_404(client):
    assert client.delete("/documents/9999").status_code == 404


def test_same_file_can_be_uploaded_again_after_delete(client):
    first = upload(client).json()
    client.delete("/documents/" + str(first["id"]))
    second = upload(client).json()
    assert second["already_uploaded"] is False
    assert client.get("/documents").json()["total"] == 1


def test_delete_only_removes_the_chosen_document(client):
    keep = upload(client, colour="white").json()
    remove = upload(client, colour="red").json()
    client.delete("/documents/" + str(remove["id"]))
    assert client.get("/documents/" + str(keep["id"])).status_code == 200
    assert client.get("/documents").json()["total"] == 1


# ---------------------------------------------------------------- the web page is never served from an old copy

def test_web_page_files_are_checked_for_freshness(client):
    reply = client.get("/app/api.js")
    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-cache"


def test_index_page_loads_scripts_with_a_version(client):
    page = client.get("/app/").text
    assert 'src="api.js?v=' in page
    assert 'href="style.css?v=' in page
