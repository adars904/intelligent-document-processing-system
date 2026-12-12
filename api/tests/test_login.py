"""Tests for sign-up, login, and for keeping every person's documents private."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from api import auth, config, database
from api.main import app
from api.models import Document, LoginSession, User
from conftest import PASSWORD
from helpers import upload


def test_documents_need_a_login(empty_client):
    assert empty_client.get("/documents").status_code == 401
    assert empty_client.get("/stats").status_code == 401
    assert empty_client.get("/review-queue").status_code == 401
    assert empty_client.get("/auth/me").status_code == 401
    assert upload(empty_client).status_code == 401


def test_identify_needs_a_login(empty_client):
    from helpers import make_test_png
    files = {"file": ("a.png", make_test_png("green"), "image/png")}
    assert empty_client.post("/identify", files=files).status_code == 401


def test_health_and_app_info_need_no_login(empty_client):
    assert empty_client.get("/health").status_code == 200
    assert empty_client.get("/app-info").status_code == 200


def test_sign_up_logs_the_person_in(empty_client):
    reply = empty_client.post("/auth/signup", json={"username": "Asha", "password": PASSWORD})
    assert reply.status_code == 200
    assert reply.json()["username"] == "asha"          # saved in lower case
    assert empty_client.get("/auth/me").json()["username"] == "asha"


def test_the_password_is_not_saved_as_text(empty_client):
    empty_client.post("/auth/signup", json={"username": "asha", "password": PASSWORD})
    db = empty_client.session_factory()
    user = db.query(User).filter(User.username == "asha").first()
    assert PASSWORD not in user.password_hash
    assert "$" in user.password_hash
    db.close()


def test_the_same_password_gets_a_different_hash_each_time():
    assert auth.hash_password(PASSWORD) != auth.hash_password(PASSWORD)


def test_a_username_can_only_be_used_once(client):
    reply = client.post("/auth/signup", json={"username": "ALICE", "password": PASSWORD})
    assert reply.status_code == 400
    assert "taken" in reply.json()["detail"]


def test_bad_usernames_and_passwords_are_rejected(empty_client):
    for username, password in [("ab", PASSWORD), ("has space", PASSWORD), ("a" * 31, PASSWORD),
                               ("good_name", "short"), ("bad-name!", PASSWORD)]:
        reply = empty_client.post("/auth/signup", json={"username": username, "password": password})
        assert reply.status_code == 400, username


def test_login_with_the_right_password(client):
    client.post("/auth/logout")
    assert client.get("/auth/me").status_code == 401

    reply = client.post("/auth/login", json={"username": "Alice", "password": PASSWORD})
    assert reply.status_code == 200
    assert client.get("/auth/me").json()["username"] == "alice"


def test_login_with_a_wrong_password_or_unknown_user(client):
    wrong = client.post("/auth/login", json={"username": "alice", "password": "not-the-password"})
    unknown = client.post("/auth/login", json={"username": "nobody", "password": PASSWORD})
    assert wrong.status_code == 401
    assert unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"]    # does not tell which part was wrong


def test_too_many_wrong_passwords_lock_the_account_for_a_while(client):
    for attempt in range(config.MAX_FAILED_LOGINS):
        reply = client.post("/auth/login", json={"username": "alice", "password": "wrong-password"})
        assert reply.status_code == 401

    blocked = client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    assert blocked.status_code == 429


def test_logout_ends_the_login(client):
    upload(client)
    assert client.post("/auth/logout").status_code == 200
    assert client.get("/documents").status_code == 401


def test_an_expired_login_stops_working(client):
    db = client.session_factory()
    session = db.query(LoginSession).first()
    session.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db.commit()
    db.close()

    assert client.get("/auth/me").status_code == 401


def test_a_made_up_cookie_does_not_work(empty_client):
    empty_client.cookies.set(config.SESSION_COOKIE, "made-up-value")
    assert empty_client.get("/documents").status_code == 401


def test_the_database_keeps_only_a_fingerprint_of_the_cookie(client):
    cookie_value = client.cookies.get(config.SESSION_COOKIE)
    db = client.session_factory()
    session = db.query(LoginSession).first()
    assert session.token_hash != cookie_value
    assert session.token_hash == auth.fingerprint(cookie_value)
    db.close()



def test_each_person_sees_only_their_own_documents(client, other_client):
    upload(client, colour="white")
    upload(client, colour="red")
    upload(other_client, colour="green")

    assert client.get("/documents").json()["total"] == 2
    assert other_client.get("/documents").json()["total"] == 1


def test_nobody_can_open_edit_approve_or_delete_another_persons_document(client, other_client):
    alice_id = upload(client).json()["id"]
    path = "/documents/" + str(alice_id)

    assert other_client.get(path).status_code == 404
    assert other_client.get(path + "/file").status_code == 404
    assert other_client.get(path + "/history").status_code == 404
    assert other_client.patch(path, json={"fields": {"gstin": "X"}}).status_code == 404
    assert other_client.post(path + "/approve").status_code == 404
    assert other_client.post(path + "/reprocess", json={}).status_code == 404
    assert other_client.delete(path).status_code == 404

    still_there = client.get(path)
    assert still_there.status_code == 200
    assert still_there.json()["fields"]["gstin"] == "07BNDCS7688P1ZK"


def test_the_review_queue_and_stats_count_only_your_documents(client, other_client):
    upload(client, colour="white")
    upload(client, colour="red")
    upload(other_client, colour="green")

    assert client.get("/review-queue").json()["total"] == 2
    assert other_client.get("/review-queue").json()["total"] == 1
    assert client.get("/stats").json()["total"] == 2
    assert other_client.get("/stats").json()["total"] == 1
    assert other_client.get("/stats").json()["by_type"]["invoice"] == 1


def test_the_same_file_from_two_people_gives_two_separate_documents(client, other_client, tmp_path):
    alice = upload(client).json()
    bob = upload(other_client).json()

    assert alice["id"] != bob["id"]
    assert bob["already_uploaded"] is False
    assert bob["uploaded_by"] == "bob"
    assert len(list(tmp_path.iterdir())) == 2


def test_deleting_your_copy_keeps_the_other_persons_file(client, other_client, tmp_path):
    alice = upload(client).json()
    bob = upload(other_client).json()

    assert client.delete("/documents/" + str(alice["id"])).status_code == 200

    assert len(list(tmp_path.iterdir())) == 1
    reply = other_client.get("/documents/" + str(bob["id"]) + "/file")
    assert reply.status_code == 200
    assert reply.content.startswith(b"\x89PNG")


def test_the_name_in_the_history_is_the_signed_in_person(client, other_client):
    document_id = upload(client).json()["id"]
    client.patch("/documents/" + str(document_id), json={"fields": {"gstin": "07BNDCS7688P1ZL"}, "changed_by": "someone_else"})
    client.post("/documents/" + str(document_id) + "/approve")

    history = client.get("/documents/" + str(document_id) + "/history").json()
    for line in history:
        assert line["changed_by"] == "alice"


def test_the_first_person_who_signs_up_receives_the_older_documents(empty_client):
    db = empty_client.session_factory()
    db.add(Document(filename="old.png", file_path="x", file_hash="h" * 64, document_type="invoice",
                    status="success", reviewed=False, fields={}, warnings=[], missing_required_fields=[],
                    uploaded_by="unknown"))
    db.commit()
    db.close()

    empty_client.post("/auth/signup", json={"username": "first", "password": PASSWORD})
    documents = empty_client.get("/documents").json()
    assert documents["total"] == 1
    assert documents["items"][0]["uploaded_by"] == "first"

    second = TestClient(app)
    second.post("/auth/signup", json={"username": "second", "password": PASSWORD})
    assert second.get("/documents").json()["total"] == 0



def test_an_older_database_gets_the_owner_column(monkeypatch):
    old_engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with old_engine.begin() as connection:
        connection.execute(text("CREATE TABLE documents (id INTEGER PRIMARY KEY, filename VARCHAR(255))"))

    monkeypatch.setattr(database, "engine", old_engine)
    database.add_owner_column_if_missing()

    with old_engine.begin() as connection:
        connection.execute(text("INSERT INTO documents (id, filename, owner_id) VALUES (1, 'a.png', 5)"))
        owner = connection.execute(text("SELECT owner_id FROM documents WHERE id = 1")).scalar()
    assert owner == 5

    database.add_owner_column_if_missing()    # running it again changes nothing and does not fail
