"""Database connection.

SQLAlchemy lets us write the same code for SQLite (easy, for testing) and
MySQL (for real use). Only DATABASE_URL in config.py changes.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from api import config

if config.DATABASE_URL.startswith("sqlite"):
    # SQLite needs this extra setting because a web server uses several threads.
    engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # pool_pre_ping reconnects if MySQL closed an idle connection.
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False)

# Every table class in models.py inherits from this Base.
Base = declarative_base()


def get_db():
    """Give one database session to a request, and always close it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Create the tables if they do not exist yet."""
    from api import models  # noqa: F401  (loading models.py registers the tables)

    Base.metadata.create_all(bind=engine)
