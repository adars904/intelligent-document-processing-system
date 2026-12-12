"""Sign-up, login and "who is this request from".

The password is never saved. Only a salted hash is saved, so even someone who
reads the database cannot read the passwords.

After login the browser gets a random code in a cookie. The database keeps only
a fingerprint (SHA-256) of that code, and the day it stops working.
"""
import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from api import config
from api.database import get_db
from api.models import Document, LoginSession, User


class SignUpError(Exception):
    """The username or password cannot be accepted."""


failed_logins = {}   # username -> times (in seconds) of the recent wrong passwords, kept in memory only


def clear_failed_logins():
    """Forget all wrong-password counts. Used by the tests."""
    failed_logins.clear()



def hash_password(password):
    """Turn a password into 'salt$hash'. A new random salt is used every time."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 200000)
    return salt + "$" + digest.hex()


def password_is_right(password, saved_hash):
    """Check a typed password against the saved 'salt$hash'."""
    salt, saved_digest = saved_hash.split("$")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 200000)
    return hmac.compare_digest(digest.hex(), saved_digest)


def clean_username(username):
    """Lower case, no spaces around it. 'Asha ' and 'asha' are the same person."""
    return username.strip().lower()


def check_new_account(username, password):
    """Raise SignUpError if the username or password is not acceptable."""
    if len(username) < 3 or len(username) > 30:
        raise SignUpError("The username must have 3 to 30 characters.")

    for character in username:
        allowed = character.isascii() and (character.isalnum() or character == "_")
        if not allowed:
            raise SignUpError("The username can only have letters, numbers and _ .")

    if len(password) < config.MIN_PASSWORD_LENGTH:
        raise SignUpError("The password must have at least " + str(config.MIN_PASSWORD_LENGTH) + " characters.")



def find_user(db, username):
    return db.query(User).filter(User.username == username).first()


def create_user(db, username, password):
    """Make a new user. The very first user also receives the documents made before login existed."""
    username = clean_username(username)
    check_new_account(username, password)

    if find_user(db, username) is not None:
        raise SignUpError("This username is already taken.")

    is_first_user = db.query(User).count() == 0

    user = User(username=username, password_hash=hash_password(password))
    db.add(user)
    db.flush()   # gives the user an id, without finishing the save yet

    if is_first_user:
        old_documents = db.query(Document).filter(Document.owner_id == None).all()  # noqa: E711
        for document in old_documents:
            document.owner_id = user.id
            if not document.uploaded_by or document.uploaded_by == "unknown":
                document.uploaded_by = user.username

    db.commit()
    db.refresh(user)
    return user



def too_many_failed_logins(username):
    """True if this username had too many wrong passwords a short time ago."""
    now = time.time()
    window = config.FAILED_LOGIN_MINUTES * 60

    recent = []
    for moment in failed_logins.get(username, []):
        if now - moment < window:
            recent.append(moment)
    failed_logins[username] = recent

    return len(recent) >= config.MAX_FAILED_LOGINS


def remember_failed_login(username):
    if username not in failed_logins:
        failed_logins[username] = []
    failed_logins[username].append(time.time())


def check_login(db, username, password):
    """Return the user if the password is right. Otherwise raise HTTPException."""
    username = clean_username(username)

    if too_many_failed_logins(username):
        raise HTTPException(status_code=429, detail="Too many wrong passwords. Please wait a few minutes and try again.")

    user = find_user(db, username)
    if user is None or not password_is_right(password, user.password_hash):
        remember_failed_login(username)
        raise HTTPException(status_code=401, detail="Wrong username or password.")

    failed_logins.pop(username, None)
    return user



def fingerprint(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def start_session(db, user):
    """Make a login for this user. Returns the random code that goes into the cookie."""
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(days=config.SESSION_DAYS)

    db.add(LoginSession(user_id=user.id, token_hash=fingerprint(token), expires_at=expires_at))
    db.commit()
    return token


def end_session(db, token):
    """Log out: forget this login."""
    if not token:
        return
    session = db.query(LoginSession).filter(LoginSession.token_hash == fingerprint(token)).first()
    if session is not None:
        db.delete(session)
        db.commit()


def session_has_expired(session):
    expires_at = session.expires_at
    if expires_at.tzinfo is None:   # SQLite gives back dates without a time zone
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at < datetime.now(timezone.utc)


def get_current_user(request: Request, db: Session = Depends(get_db)):
    """Every endpoint that needs a signed-in person asks for this. No valid login means 401."""
    token = request.cookies.get(config.SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in.")

    session = db.query(LoginSession).filter(LoginSession.token_hash == fingerprint(token)).first()
    if session is None or session_has_expired(session):
        raise HTTPException(status_code=401, detail="Please sign in.")

    user = db.query(User).filter(User.id == session.user_id).first()
    if user is None:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return user
