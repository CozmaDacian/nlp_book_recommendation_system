import pytest
import json

from alembic import command
from sqlalchemy import select
from book_recommender.book_links import import_book_links, link_record
from book_recommender.database.platform import book_links


def test_link_verification_is_preserved():
    record = {"book_id": 1, "source": "gutenberg", "kind": "text", "scope": "book",
              "url": "https://www.gutenberg.org/ebooks/174",
              "verification": {"rights": "public_domain_us_claim"}}
    assert link_record(record)["verification"] == record["verification"]
    assert link_record({k: v for k, v in record.items() if k != "verification"})["verification"] is None


def test_link_verification_requires_an_object():
    with pytest.raises(ValueError, match="verification"):
        link_record({"book_id": 1, "source": "wikisource", "kind": "reference",
                     "url": "https://en.wikisource.org/?curid=1", "verification": "unknown"})


def test_audit_reclassifies_existing_link(catalog_engine, alembic_config, tmp_path):
    command.upgrade(alembic_config, "head")
    with catalog_engine.begin() as conn:
        work_id = conn.exec_driver_sql(
            "INSERT INTO works (title) VALUES ('Link verification fixture') RETURNING id"
        ).scalar_one()
    path = tmp_path / "links.jsonl"
    record = {"book_id": work_id, "source": "gutenberg", "kind": "text", "scope": "book",
              "url": "https://www.gutenberg.org/ebooks/174"}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert import_book_links(catalog_engine, path) == 1
    record.update(kind="reference", scope=None, verification={"rights": "unknown"})
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert import_book_links(catalog_engine, path) == 0
    with catalog_engine.connect() as conn:
        row = conn.execute(select(book_links).where(book_links.c.work_id == work_id)).mappings().one()
        assert row["kind"] == "reference" and row["scope"] is None
        assert row["verification"]["rights"] == "unknown"
