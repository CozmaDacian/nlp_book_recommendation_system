import pytest
from alembic import command
from psycopg import errors
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from book_recommender.database.models import (
    Edition,
    EditionSourceIdentifier,
    Work,
    WorkSourceIdentifier,
)


def test_migration_cycle(catalog_engine, alembic_config):
    expected_tables = {
        "works",
        "editions",
        "work_source_identifiers",
        "edition_source_identifiers",
        "book_links",
    }

    command.upgrade(alembic_config, "head")
    assert expected_tables <= set(inspect(catalog_engine).get_table_names())

    command.downgrade(alembic_config, "base")
    assert expected_tables.isdisjoint(inspect(catalog_engine).get_table_names())

    command.upgrade(alembic_config, "head")
    assert expected_tables <= set(inspect(catalog_engine).get_table_names())
    command.check(alembic_config)


def test_bilingual_editions_round_trip(catalog_session):
    work = Work(
        title="The Hidden Garden",
        editions=[
            Edition(title="Grădina ascunsă din Iași", language_code="ro"),
            Edition(title="The Hidden Garden", language_code="en", isbn="9780000000002"),
        ],
    )
    catalog_session.add(work)
    catalog_session.flush()
    work_id = work.id
    catalog_session.expunge_all()

    stored = catalog_session.get(Work, work_id)
    assert stored is not None
    assert {
        (edition.language_code, edition.title, edition.isbn)
        for edition in stored.editions
    } == {
        ("ro", "Grădina ascunsă din Iași", None),
        ("en", "The Hidden Garden", "9780000000002"),
    }


def test_edition_rejects_missing_work(catalog_session):
    catalog_session.add(Edition(title="Test Edition", work_id=-1))

    with pytest.raises(IntegrityError) as error:
        catalog_session.flush()

    assert isinstance(error.value.orig, errors.ForeignKeyViolation)


@pytest.mark.parametrize("entity", ["work", "edition"])
def test_source_ids_are_unique_within_each_source(catalog_session, entity):
    work = Work(title="Test Work", editions=[Edition(title="Test Edition")])
    catalog_session.add(work)
    catalog_session.flush()

    if entity == "work":
        model = WorkSourceIdentifier
        parent = {"work_id": work.id}
    else:
        model = EditionSourceIdentifier
        parent = {"edition_id": work.editions[0].id}

    catalog_session.add_all(
        [
            model(**parent, external_id="123", source="catalog-a"),
            model(**parent, external_id="123", source="catalog-b"),
        ]
    )
    catalog_session.flush()
    catalog_session.add(model(**parent, external_id="123", source="catalog-a"))

    with pytest.raises(IntegrityError) as error:
        catalog_session.flush()

    assert isinstance(error.value.orig, errors.UniqueViolation)
