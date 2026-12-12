"""Database connection.

SQLAlchemy lets us write the same code for SQLite (easy, for testing) and
MySQL (for real use). Only DATABASE_URL in config.py changes.
"""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from api import config

if config.DATABASE_URL.startswith("sqlite"):
    engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False)

Base = declarative_base()


def get_db():
    """Give one database session to a request, and always close it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def add_owner_column_if_missing():
    """Older databases were made before documents had an owner. Add the column to them.

    create_all() only makes new tables, it never changes a table that already exists.
    """
    column_names = []
    for column in inspect(engine).get_columns("documents"):
        column_names.append(column["name"])

    if "owner_id" not in column_names:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE documents ADD COLUMN owner_id INTEGER"))


def create_tables():
    """Create the tables if they do not exist yet."""
    from api import models  # noqa: F401  (loading models.py registers the tables)

    Base.metadata.create_all(bind=engine)
    add_owner_column_if_missing()
