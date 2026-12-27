from os import environ
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy.engine import make_url

from book_recommender.database.database import create_database_engine, create_session_factory


@pytest.fixture(scope="session")
def catalog_engine():
    admin_url = environ.get("TEST_DATABASE_URL")
    if not admin_url:
        pytest.fail("Set TEST_DATABASE_URL or run docker compose run --rm test.")

    database_name = f"catalog_test_{uuid4().hex}"
    admin_engine = create_database_engine(admin_url)
    catalog_url = make_url(admin_url).set(database=database_name)
    catalog_engine = create_database_engine(catalog_url)

    try:
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)).as_string()
            )
            try:
                yield catalog_engine
            finally:
                catalog_engine.dispose()
                conn.exec_driver_sql(
                    sql.SQL("DROP DATABASE {}").format(sql.Identifier(database_name)).as_string()
                )
    finally:
        admin_engine.dispose()


@pytest.fixture
def alembic_config(catalog_engine, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", catalog_engine.url.render_as_string(hide_password=False))
    return Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))


@pytest.fixture
def catalog_session(catalog_engine, alembic_config):
    command.upgrade(alembic_config, "head")
    with catalog_engine.connect() as conn:
        transaction = conn.begin()
        session_factory = create_session_factory(catalog_engine)
        try:
            with session_factory(bind=conn, join_transaction_mode="create_savepoint") as session:
                yield session
        finally:
            transaction.rollback()
