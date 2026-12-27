from os import environ

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session, sessionmaker


def create_database_engine(url: str | URL | None = None) -> Engine:
    if url is None:
        url = environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("Set DATABASE_URL to a PostgreSQL connection URL.")

    return create_engine(url, pool_pre_ping=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine)
