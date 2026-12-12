"""Test setup shared by all API tests.

The slow parts (the CNN and the OCR) are replaced by tiny fake functions, so
the tests run in a second and need no model, no Tesseract and no MySQL.
The database is a throw-away SQLite database that lives only in memory.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api import auth, config, service
from api.database import Base, get_db
from api.main import app
from helpers import fake_classify, fake_process_document

PASSWORD = "correct-horse-1"


@pytest.fixture
def empty_client(tmp_path, monkeypatch):
    """A test client wired to an in-memory database and the fake pipeline. Nobody is signed in."""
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
    auth.clear_failed_logins()

    client = TestClient(app)
    client.session_factory = TestSession   # lets a test look at the database directly
    yield client

    app.dependency_overrides.clear()


@pytest.fixture
def client(empty_client):
    """The same client, with the user 'alice' signed in. Most tests use this one."""
    reply = empty_client.post("/auth/signup", json={"username": "alice", "password": PASSWORD})
    assert reply.status_code == 200
    return empty_client


@pytest.fixture
def other_client(client):
    """A second browser, with the user 'bob' signed in. It has its own cookie, and shares the database."""
    second = TestClient(app)
    reply = second.post("/auth/signup", json={"username": "bob", "password": PASSWORD})
    assert reply.status_code == 200
    return second
