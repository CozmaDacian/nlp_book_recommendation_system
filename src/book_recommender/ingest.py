
"""Register immutable source releases and apply normalized records in batches."""

from collections import Counter
from dataclasses import replace
from hashlib import file_digest, sha256
from itertools import batched, islice
from math import isfinite
from os import environ
from pathlib import Path
import re

from sqlalchemy import bindparam, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as upsert

from .constants import PASSAGE_STEP_WORDS as CHUNK_STEP, PASSAGE_WORDS as CHUNK_WORDS, SOURCE_BATCH_SIZE as BATCH_SIZE
from .book_links import link_record
from .database.models import Edition, EditionSourceIdentifier, Work, WorkSourceIdentifier
from .database.platform import book_links, documents, issues, passages, releases, reviews
from .database.recommendations import descriptions, interactions
from .jobs import checkpoint, enqueue, finish, lock_claim
from .collection.research import DescriptionRecord, DescriptionSource, InteractionRecord, InteractionSource
from .collection.sources import SourceSpec
from .collection.sources import CatalogRecord, RejectedRecord, ReviewRecord, SOURCES, TextRecord


IMPORT_SOURCES = {
    **SOURCES,
    "goodreads-descriptions": SourceSpec("goodreads", DescriptionSource(goodreads=True), "description", True),
    "goodreads-interactions": SourceSpec("goodreads", InteractionSource(goodreads=True), "interaction", True),
    "openlibrary-descriptions": SourceSpec("openlibrary", DescriptionSource(), "description", True),
    "amazon-books-interactions": SourceSpec("amazon-books", InteractionSource(), "interaction", True),
}


def artifact_path(relative):
    root = Path(environ.get("DATA_DIR", "data")).resolve()
    candidate = (root / relative).resolve()
    if Path(relative).is_absolute() or not candidate.is_relative_to(root):
        raise ValueError("Artifact must be inside DATA_DIR")
    if not candidate.is_file():
        raise ValueError("Artifact file does not exist inside DATA_DIR")
    return candidate


def register(conn, request):
    source = request["source"]
    spec = IMPORT_SOURCES[source]
    permitted = request.get("review_use")
    if spec.approval_required and permitted not in {"academic", "authorized"}:
        raise ValueError("This source requires an explicit research-use approval")
    if spec.provider == "goodreads" and permitted != "academic":
        raise ValueError("UCSD Goodreads is restricted to academic use")
    artifact_path(request["artifact"])
    values = {
        "provider": source, "version": request["version"],
        "artifact": request["artifact"], "sha256": request["sha256"],
        "source_url": request["source_url"], "terms_url": request["terms_url"],
        "review_use": permitted,
    }
    conn.execute(upsert(releases).values(**values).on_conflict_do_nothing(
        index_elements=[releases.c.provider, releases.c.version]
    ))
    release = conn.execute(select(releases).where(
        releases.c.provider == source, releases.c.version == request["version"]
    )).mappings().one()
    if any(release[key] != value for key, value in values.items()):
        raise ValueError("Source release already exists with a different manifest")
    return enqueue(conn, "import", {"release_id": release.id}, f"import:{release.id}")


def lookup(conn, model, provider, key):
    if not key:
        return None
    table = model.__table__
    parent = table.c.work_id if model is WorkSourceIdentifier else table.c.edition_id
    return conn.execute(select(parent).where(
        table.c.source == provider, table.c.external_id == key
    )).scalar_one_or_none()


def ensure_work(conn, provider, external_id, title):
    work_id = lookup(conn, WorkSourceIdentifier, provider, external_id)
    if work_id is None:
        work_id = conn.execute(
            insert(Work).values(title=title).returning(Work.id)
        ).scalar_one()
        conn.execute(insert(WorkSourceIdentifier).values(
            work_id=work_id, source=provider, external_id=external_id
        ))
    return work_id


def match_isbn(conn, value):
    if not value:
        return None
    matches = conn.execute(select(Edition.id).where(Edition.isbn == value).limit(2)).scalars().all()
    return matches[0] if len(matches) == 1 else None


def edition(conn, provider, key, title, lang, isbn):
    edition_id = lookup(conn, EditionSourceIdentifier, provider, key)
    if edition_id is not None:
        return edition_id
    existing = match_isbn(conn, isbn)
    if existing is not None:
        conn.execute(insert(EditionSourceIdentifier).values(
            edition_id=existing, source=provider, external_id=key
        ))
        return existing
    work_id = ensure_work(conn, provider, f"edition:{key}", title)
    edition_id = conn.execute(insert(Edition).values(
        work_id=work_id, title=title, language_code=lang, isbn=isbn
    ).returning(Edition.id)).scalar_one()
    conn.execute(insert(EditionSourceIdentifier).values(
        edition_id=edition_id, source=provider, external_id=key
    ))
    return edition_id


def owning_work(conn, edition_id):
    return conn.execute(select(Edition.work_id).where(Edition.id == edition_id)).scalar_one()


def source_edition_for_work(conn, provider, record):
    key = f"text:{record.target_work_id}:{record.external_id}"
    existing = lookup(conn, EditionSourceIdentifier, provider, key)
    if existing is not None:
        return existing
    edition_id = conn.execute(insert(Edition).values(
        work_id=record.target_work_id, title=record.title, language_code=record.language_code,
    ).returning(Edition.id)).scalar_one()
    conn.execute(insert(EditionSourceIdentifier).values(
        edition_id=edition_id, source=provider, external_id=key,
    ))
    return edition_id


def chunk_text(body):
    matches = list(re.finditer(r"\S+", body))
    for ordinal, index in enumerate(range(0, len(matches), CHUNK_STEP)):
        start = matches[index].start()
        end = matches[min(index + CHUNK_WORDS, len(matches)) - 1].end()
        yield {"ordinal": ordinal, "start_char": start, "end_char": end, "body": body[start:end]}
        if index + CHUNK_WORDS >= len(matches):
            break


def save_record(conn, spec, release_id, record):
    if isinstance(record, RejectedRecord):
        return record.reason
    if not record.external_id:
        return "Missing source ID"
    if isinstance(record, TextRecord):
        body = record.body.replace("\r\n", "\n").replace("\x00", "").strip()
        if not record.title or not body:
            return "Missing text or title"
        if record.target_work_id is not None:
            if conn.execute(select(Work.id).where(Work.id == record.target_work_id)).scalar_one_or_none() is None:
                return "Target work does not exist"
            edition_id = source_edition_for_work(conn, spec.provider, record)
        else:
            edition_id = lookup(conn, EditionSourceIdentifier, record.catalog_provider, record.edition_id)
            edition_id = edition_id or edition(
                conn, spec.provider, record.external_id, record.title, record.language_code, record.isbn
            )
        doc = conn.execute(upsert(documents).values(
            release_id=release_id, edition_id=edition_id, external_id=record.external_id,
            language_code=record.language_code, title=record.title,
            text_sha256=sha256(body.encode()).hexdigest(), is_excerpt=record.is_excerpt,
        ).on_conflict_do_nothing(index_elements=[
            documents.c.release_id, documents.c.external_id
        ]).returning(documents.c.id)).scalar_one_or_none()
        if doc is not None:
            for group in batched(chunk_text(body), BATCH_SIZE):
                conn.execute(insert(passages), [dict(chunk, document_id=doc) for chunk in group])
        if record.source_url:
            link = link_record({
                "book_id": owning_work(conn, edition_id), "source": spec.provider, "kind": "text",
                "scope": "book", "language": record.language_code, "url": record.source_url,
            })
            conn.execute(upsert(book_links).values(**link).on_conflict_do_nothing(
                index_elements=[book_links.c.work_id, book_links.c.url],
            ))
        return None
    raise TypeError("Unsupported source record type")


def bulk_research(conn, spec, release_id, group):
    keys = {record.book_id for record in group if isinstance(record, (DescriptionRecord, InteractionRecord))}
    source_editions = EditionSourceIdentifier.__table__
    linked = {key: (edition, work) for key, edition, work in conn.execute(
        select(source_editions.c.external_id, Edition.id, Edition.work_id)
        .join(Edition, Edition.id == source_editions.c.edition_id)
        .where(source_editions.c.source == spec.provider, source_editions.c.external_id.in_(keys))
    )}
    source_works = WorkSourceIdentifier.__table__
    work_links = dict(conn.execute(select(source_works.c.external_id, source_works.c.work_id).where(
        source_works.c.source == spec.provider, source_works.c.external_id.in_(keys - linked.keys())
    )).tuples().all())
    failures, values = {}, []
    for index, record in enumerate(group):
        if isinstance(record, RejectedRecord):
            failures[index] = record.reason
            continue
        if not record.external_id:
            failures[index] = "Missing source ID"
            continue
        edition_id, work_id = linked.get(record.book_id, (None, work_links.get(record.book_id)))
        if work_id is None and record.isbn:
            matches = conn.execute(select(Edition.id, Edition.work_id).where(
                Edition.isbn == record.isbn
            ).limit(2)).all()
            if len(matches) > 1:
                failures[index] = "Ambiguous ISBN match"
                continue
            if matches:
                edition_id, work_id = matches[0]
        if isinstance(record, DescriptionRecord):
            if not record.body or work_id is None:
                failures[index] = "Description lacks text or a verified catalog match"
                continue
            values.append(dict(
                release_id=release_id, external_id=record.external_id, work_id=work_id, edition_id=edition_id,
                body=record.body, language_code=record.language, display_allowed=record.display_allowed,
            ))
        else:
            if not record.reader_id:
                failures[index] = "Missing provider reader ID"
                continue
            values.append(dict(
                provider=spec.provider, external_id=record.external_id, release_id=release_id,
                reader_id=sha256(f"{spec.provider}:{record.reader_id}".encode()).hexdigest(),
                source_book_id=record.book_id, work_id=work_id, rating=record.rating,
                occurred_at=record.occurred_at,
            ))
            if work_id is None:
                failures[index] = "Interaction has no verified catalog match"
    if values and spec.kind == "description":
        conn.execute(upsert(descriptions).on_conflict_do_nothing(), values)
    elif values:
        statement = upsert(interactions)
        conn.execute(statement.on_conflict_do_update(
            index_elements=[interactions.c.provider, interactions.c.external_id],
            set_={field: statement.excluded[field] for field in (
                "release_id", "reader_id", "source_book_id", "work_id", "rating", "occurred_at",
            )},
        ), values)
    return failures


def bulk_reviews(conn, provider, release_id, group, *, require_book_text=False):
    keys = {
        record.source_book_id for record in group
        if isinstance(record, ReviewRecord) and record.source_book_id
    }
    linked = {
        external_id: (edition_id, work_id)
        for external_id, edition_id, work_id in conn.execute(
            select(EditionSourceIdentifier.external_id, Edition.id, Edition.work_id)
            .join(Edition, Edition.id == EditionSourceIdentifier.edition_id)
            .where(EditionSourceIdentifier.source == provider,
                   EditionSourceIdentifier.external_id.in_(keys))
        )
    } if keys else {}

    with_text = set()
    if require_book_text:
        work_ids = {work_id for _, work_id in linked.values()}
        work_ids.update(record.target_work_id for record in group
                        if isinstance(record, ReviewRecord) and record.target_work_id is not None)
        with_text = set(conn.execute(select(Edition.work_id).join(
            documents, documents.c.edition_id == Edition.id
        ).join(passages, passages.c.document_id == documents.c.id).where(
            Edition.work_id.in_(work_ids)
        ).distinct()).scalars())
        linked = {key: pair for key, pair in linked.items() if pair[1] in with_text}

    values, failures = [], {}
    for index, record in enumerate(group):
        if isinstance(record, RejectedRecord):
            failures[index] = record.reason
            continue
        if not record.external_id or not record.body:
            failures[index] = "Missing review source ID or text"
            continue
        if record.rating is not None and (not isfinite(record.rating) or not 1 <= record.rating <= 5):
            failures[index] = "Invalid rating on a five-star scale"
            continue
        edition_id, work_id = linked.get(record.source_book_id, (None, None))
        if require_book_text and record.target_work_id is not None:
            if record.target_work_id in with_text and work_id in (None, record.target_work_id):
                work_id = record.target_work_id
            else:
                edition_id, work_id = None, None
        if work_id is None:
            failures[index] = "Review has no verified catalog match"
            if require_book_text:
                continue
        values.append({
            "release_id": release_id, "provider": provider, "external_id": record.external_id,
            "source_book_id": record.source_book_id, "edition_id": edition_id, "work_id": work_id,
            "language_code": record.language_code, "body": record.body, "title": record.title,
            "rating": record.rating, "reviewed_at": record.reviewed_at,
        })
    if values:
        stmt = upsert(reviews)
        conn.execute(stmt.on_conflict_do_update(
            index_elements=[reviews.c.provider, reviews.c.external_id],
            set_={field: stmt.excluded[field] for field in (
                "release_id", "source_book_id", "edition_id", "work_id",
                "language_code", "body", "title", "rating", "reviewed_at"
            )},
        ), values)
    return failures


def bulk_catalog(conn, group, *, provider, editions, refresh=True):
    model = Edition if editions else Work
    identifiers = EditionSourceIdentifier if editions else WorkSourceIdentifier
    parent = identifiers.edition_id if editions else identifiers.work_id
    target = model.__table__
    unique = {}
    errors = {}
    for index, record in enumerate(group):
        if isinstance(record, RejectedRecord):
            errors[index] = record.reason
        elif not record.external_id or not record.title:
            errors[index] = "Missing source ID or title"
        elif record.external_id in unique:
            errors[index] = "Duplicate source ID in the batch"
        else:
            unique[record.external_id] = (index, record)
    if not unique:
        return errors

    existing = dict(conn.execute(select(identifiers.external_id, parent).where(
        identifiers.source == provider, identifiers.external_id.in_(unique)
    )).tuples().all())
    parents = {}
    if editions:
        work_keys = {record.work_id for _, record in unique.values() if record.work_id}
        parents = dict(conn.execute(select(
            WorkSourceIdentifier.external_id, WorkSourceIdentifier.work_id
        ).where(
            WorkSourceIdentifier.source == provider,
            WorkSourceIdentifier.external_id.in_(work_keys),
        )).tuples().all())

    new_keys, new_rows, changes = [], [], []
    for key, (index, record) in unique.items():
        values = {"title": record.title}
        if editions:
            work_id = parents.get(record.work_id)
            if work_id is None:
                errors[index] = "Missing or ambiguous source work link"
                continue
            values.update(work_id=work_id, language_code=record.language_code, isbn=record.isbn)
        if key in existing:
            if refresh:
                changes.append(dict(values, row_id=existing[key]))
        else:
            new_keys.append(key)
            new_rows.append(values)

    if new_rows:
        ids = conn.execute(
            insert(target).returning(target.c.id, sort_by_parameter_order=True), new_rows
        ).scalars().all()
        conn.execute(insert(identifiers.__table__), [
            {"source": provider, "external_id": key, parent.key: row_id}
            for key, row_id in zip(new_keys, ids, strict=True)
        ])
    if changes:
        fields = ("title", "work_id", "language_code", "isbn") if editions else ("title",)
        # SQLAlchemy reserves column-named binds for core UPDATE parameters.
        values = {field: bindparam(f"new_{field}") for field in fields}
        parameters = [
            {"row_id": item["row_id"], **{f"new_{key}": item[key] for key in fields}}
            for item in changes
        ]
        conn.execute(update(target).where(target.c.id == bindparam("row_id")).values(values), parameters)
    return errors


def bulk_review_catalog(conn, group, *, provider):
    records, failures = {}, {}
    for index, record in enumerate(group):
        if isinstance(record, RejectedRecord):
            failures[index] = record.reason
        elif not record.external_id or not record.title:
            failures[index] = "Missing source ID or title"
        elif record.external_id in records:
            failures[index] = "Duplicate source ID in the batch"
        else:
            records[record.external_id] = (index, record)
    if not records:
        return failures

    source_editions = EditionSourceIdentifier.__table__
    edition_table = Edition.__table__
    existing = set(conn.execute(select(source_editions.c.external_id).where(
        source_editions.c.source == provider, source_editions.c.external_id.in_(records)
    )).scalars())
    isbns = {record.isbn for _, record in records.values() if record.isbn}
    matches = dict(conn.execute(
        select(edition_table.c.isbn, func.min(edition_table.c.id))
        .where(edition_table.c.isbn.in_(isbns))
        .group_by(edition_table.c.isbn).having(func.count() == 1)
    ).tuples().all()) if isbns else {}

    aliases, pending, indices, works = [], [], [], {}
    for key, (index, record) in records.items():
        if key in existing:
            continue
        matched_id = matches.get(record.isbn)
        if matched_id is not None:
            aliases.append({"source": provider, "external_id": key, "edition_id": matched_id})
            continue
        work_key = record.work_id or f"edition:{key}"
        works.setdefault(work_key, CatalogRecord(work_key, record.title))
        pending.append(replace(record, work_id=work_key))
        indices.append(index)

    if aliases:
        conn.execute(insert(source_editions), aliases)
    if pending:
        bulk_catalog(conn, tuple(works.values()), provider=provider, editions=False, refresh=False)
        rejected = bulk_catalog(conn, pending, provider=provider, editions=True)
        failures.update({indices[index]: reason for index, reason in rejected.items()})

    conn.execute(update(reviews).where(
        reviews.c.provider == provider,
        reviews.c.work_id.is_(None),
        reviews.c.source_book_id.in_(records),
        source_editions.c.source == provider,
        source_editions.c.external_id == reviews.c.source_book_id,
        edition_table.c.id == source_editions.c.edition_id,
    ).values(edition_id=edition_table.c.id, work_id=edition_table.c.work_id))
    return failures


def run_import(engine, job):
    with engine.connect() as conn:
        release = conn.execute(select(releases).where(
            releases.c.id == job.payload["release_id"]
        )).mappings().one()
    path = artifact_path(release.artifact)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != release.sha256:
            raise ValueError("Artifact SHA-256 does not match the registered release")
    spec = IMPORT_SOURCES[release.provider]
    rows = islice(spec.adapter.records(path), job.next_row, None)
    counts, offset = Counter(job.counts), job.next_row
    for group in batched(rows, BATCH_SIZE):
        with engine.begin() as conn:
            lock_claim(conn, job)
            if spec.kind != "reviews":
                conn.execute(text("SELECT pg_advisory_xact_lock(212009001)"))
            failures = None
            if spec.kind == "reviews":
                failures = bulk_reviews(
                    conn, spec.provider, release.id, group,
                    require_book_text=release.provider in {"amazon-books-paired-reviews", "goodreads-paired-reviews"},
                )
            elif spec.kind in {"description", "interaction"}:
                failures = bulk_research(conn, spec, release.id, group)
            elif spec.provider == "openlibrary":
                failures = bulk_catalog(
                    conn, group, provider=spec.provider, editions=release.provider == "openlibrary-editions"
                )
            elif release.provider == "gutenberg-catalog":
                bulk_catalog(conn, group, provider=spec.provider, editions=False)
                failures = bulk_catalog(conn, group, provider=spec.provider, editions=True)
            elif spec.kind == "catalog":
                failures = bulk_review_catalog(conn, group, provider=spec.provider)
            batch_issues = []
            for index, record in enumerate(group):
                offset += 1
                reason = (
                    failures.get(index) if failures is not None
                    else save_record(conn, spec, release.id, record)
                )
                if reason:
                    label = "unmatched" if reason.endswith("has no verified catalog match") else "rejected"
                    counts[label] += 1
                    batch_issues.append({
                        "job_id": job.id, "row_number": offset,
                        "external_id": getattr(record, "external_id", None), "reason": reason,
                    })
                else:
                    counts["accepted"] += 1
            if batch_issues:
                issue = upsert(issues)
                conn.execute(issue.on_conflict_do_update(
                    index_elements=[issues.c.job_id, issues.c.row_number],
                    set_={"external_id": issue.excluded.external_id, "reason": issue.excluded.reason},
                ), batch_issues)
            checkpoint(conn, job, offset, dict(counts))
    with engine.begin() as conn:
        finish(conn, job)
