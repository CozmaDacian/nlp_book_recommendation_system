"""Attach approved source URLs to books without downloading book text."""

from itertools import batched
import re
from urllib.parse import urlsplit

from sqlalchemy import func, literal, select
from sqlalchemy.dialects.postgresql import insert

from .constants import BOOK_LINK_KINDS, BOOK_TEXT_LINK_SCOPES, GUTENBERG_EBOOK_URL, SOURCE_BATCH_SIZE
from .db.models import Edition, EditionSourceIdentifier, Work
from .db.platform import book_links
from .sources import clean, json_records, language


def link_record(record):
    if not isinstance(record, dict):
        raise ValueError("Book link records must be JSON objects")
    work_id = record.get("book_id")
    if type(work_id) is not int or work_id < 1:
        raise ValueError("Book link needs a positive integer book_id")
    source = clean(record.get("source")).lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", source):
        raise ValueError(f"Book {work_id} needs a source name such as wikisource")
    kind, scope = record.get("kind"), record.get("scope")
    allowed_scopes = BOOK_TEXT_LINK_SCOPES if kind == "text" else (None,)
    if kind not in BOOK_LINK_KINDS or scope not in allowed_scopes:
        raise ValueError(f"Book {work_id} needs a reference link or a book or chapter text link")
    url = clean(record.get("url"))
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or any(char.isspace() for char in url) or len(url) > 2048):
        raise ValueError(f"Book {work_id} needs a valid HTTPS source URL")
    return {
        "work_id": work_id, "source": source, "kind": kind, "scope": scope, "url": url,
        "language_code": language(record.get("language")), "revision": clean(record.get("revision")) or None,
    }


def inserted_count(conn, statement):
    added = statement.returning(book_links.c.id).cte("added_book_links")
    return conn.execute(select(func.count()).select_from(added)).scalar_one()


def import_book_links(engine, path):
    inserted = 0
    with engine.begin() as conn:
        for batch in batched((link_record(row) for row in json_records(path)), SOURCE_BATCH_SIZE):
            requested = {row["work_id"] for row in batch}
            found = set(conn.execute(select(Work.id).where(Work.id.in_(requested))).scalars())
            if missing := requested - found:
                raise ValueError(f"Unknown book IDs: {', '.join(map(str, sorted(missing)))}")
            stmt = insert(book_links).values(list(batch)).on_conflict_do_nothing(
                index_elements=[book_links.c.work_id, book_links.c.url],
            )
            inserted += inserted_count(conn, stmt)
    return inserted


def seed_gutenberg_links(engine):
    """Derive official URLs only from Gutenberg ebook IDs already in the catalog."""
    identifiers = EditionSourceIdentifier
    rows = select(
        Edition.work_id, literal("gutenberg"), literal("text"), literal("book"),
        Edition.language_code, func.concat(GUTENBERG_EBOOK_URL, identifiers.external_id),
    ).join(identifiers, identifiers.edition_id == Edition.id).where(
        identifiers.source == "gutenberg", identifiers.external_id.op("~")(r"^[1-9][0-9]{0,9}$"),
    ).order_by(Edition.work_id, identifiers.external_id)
    stmt = insert(book_links).from_select(
        ["work_id", "source", "kind", "scope", "language_code", "url"], rows,
    ).on_conflict_do_nothing(index_elements=[book_links.c.work_id, book_links.c.url])
    with engine.begin() as conn:
        return inserted_count(conn, stmt)
