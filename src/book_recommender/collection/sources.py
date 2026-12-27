
"""Typed source adapters for pinned local artifacts."""

import csv
import gzip
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Protocol
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring
from defusedxml.common import DefusedXmlException

from ..constants import LANGUAGE_ALIASES, TEI_NAMESPACE, XML_ID


def clean(value):
    return str(value or "").replace("\x00", "").strip()


def language(value):
    code = clean(value).rsplit("/", 1)[-1].lower().replace("_", "-")
    return LANGUAGE_ALIASES.get(code, code) or None


def isbn(value):
    code = re.sub(r"[\s-]", "", clean(value)).upper()
    return code if re.fullmatch(r"(?:[0-9]{13}|[0-9]{9}[0-9X])", code) else None


@dataclass(frozen=True)
class CatalogRecord:
    external_id: str
    title: str
    work_id: str | None = None
    language_code: str | None = None
    isbn: str | None = None
    is_edition: bool = False


@dataclass(frozen=True)
class TextRecord:
    external_id: str
    title: str
    language_code: str
    body: str
    isbn: str | None = None
    catalog_provider: str | None = None
    edition_id: str | None = None
    target_work_id: int | None = None
    source_url: str | None = None
    is_excerpt: bool = False


@dataclass(frozen=True)
class ReviewRecord:
    external_id: str
    body: str
    source_book_id: str | None
    language_code: str | None = None
    rating: float | None = None
    title: str | None = None
    reviewed_at: datetime | None = None
    target_work_id: int | None = None


@dataclass(frozen=True)
class RejectedRecord:
    reason: str
    external_id: str | None = None


class CatalogSource(Protocol):
    def records(self, path: Path) -> Iterator[CatalogRecord | RejectedRecord]: ...


class TextSource(Protocol):
    def records(self, path: Path) -> Iterator[TextRecord | RejectedRecord]: ...


class ReviewSource(Protocol):
    def records(self, path: Path) -> Iterator[ReviewRecord | RejectedRecord]: ...


def input_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as stream:
        yield from stream


def json_records(path):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=1000):
                yield from batch.to_pylist()
        return
    for line in input_lines(path):
        try:
            row = json.loads(line)
            yield row if isinstance(row, dict) else RejectedRecord("Expected a JSON object")
        except ValueError:
            yield RejectedRecord("Invalid JSON")


class OpenLibrary:
    def __init__(self, *, editions):
        self.editions = editions

    def records(self, path):
        for line in input_lines(path):
            try:
                _, external_id, _, _, raw = line.rstrip("\n").split("\t", 4)
                row = json.loads(raw)
                works = row.get("works") or []
                languages = row.get("languages") or []
                codes = {language(entry["key"]) for entry in languages}
                values = row.get("isbn_13") or row.get("isbn_10") or []
                yield CatalogRecord(
                    external_id, clean(row.get("title")),
                    works[0]["key"] if len(works) == 1 else None,
                    next(iter(codes)) if len(codes) == 1 else None,
                    next((valid for value in values if (valid := isbn(value))), None),
                    self.editions,
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                yield RejectedRecord("Invalid Open Library record")


class GutenbergCatalog:
    def records(self, path):
        for row in csv.DictReader(input_lines(path)):
            if clean(row.get("Type")).lower() != "text":
                yield RejectedRecord("Outside the Text media type", clean(row.get("Text#")))
                continue
            key = clean(row.get("Text#"))
            raw_language = clean(row.get("Language"))
            codes = {language(code) for code in re.split(r"[,;]", raw_language) if code.strip()}
            yield CatalogRecord(
                key, clean(row.get("Title")), key,
                next(iter(codes)) if len(codes) == 1 else None,
                is_edition=True,
            )


class GoodreadsCatalog:
    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            yield CatalogRecord(
                clean(row.get("book_id")), clean(row.get("title")),
                clean(row.get("work_id")) or None, language(row.get("language_code")),
                isbn(row.get("isbn13")) or isbn(row.get("isbn")), True,
            )


class AmazonCatalog:
    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            details = row.get("details")
            details = details if isinstance(details, dict) else {}
            yield CatalogRecord(
                clean(row.get("parent_asin")), clean(row.get("title")),
                isbn=isbn(details.get("ISBN-13")) or isbn(details.get("ISBN-10")),
                is_edition=True,
            )


class ELTeC:
    def __init__(self, language_code):
        self.language_code = language_code

    def records(self, path):
        ns = TEI_NAMESPACE
        xml = "{http://www.w3.org/XML/1998/namespace}"
        with ZipFile(path) as archive:
            members = []
            for entry in archive.infolist():
                parts = Path(entry.filename).parts
                if Path(entry.filename).suffix == ".xml" and any(
                    part in {"level0", "level1"} for part in parts
                ):
                    members.append(entry)
            if not members:
                raise ValueError("No ELTeC level0 or level1 XML files found")
            # Prefer the richer encoding when the same title exists at both levels.
            seen = set()
            for entry in sorted(members, key=lambda x: ("level1" not in x.filename, x.filename)):
                if entry.file_size > 30 * 1024 * 1024:
                    yield RejectedRecord("TEI member exceeds the size limit", entry.filename)
                    continue
                try:
                    root = fromstring(archive.read(entry))
                    key = root.get(XML_ID) or Path(entry.filename).stem
                    if key in seen:
                        continue
                    seen.add(key)
                    title = root.find(".//t:titleStmt/t:title", ns)
                    body = root.find("t:text/t:body", ns)
                    if title is None or body is None:
                        yield RejectedRecord("TEI title or body missing", key)
                        continue
                    paragraphs = body.findall(".//t:p", ns)
                    text = "\n\n".join("".join(p.itertext()).strip() for p in (paragraphs or [body]))
                    yield TextRecord(
                        key, clean("".join(title.itertext())),
                        language(root.get(xml + "lang")) or self.language_code, text,
                    )
                except (ValueError, SyntaxError, DefusedXmlException):
                    yield RejectedRecord("Invalid TEI XML", entry.filename)


class TranscribedJSONL:
    """Normalized export for approved Gutenberg, Wikisource, LUMRO or POP-LITE text."""

    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            work_id = row.get("work_id")
            if work_id is not None and (type(work_id) is not int or work_id < 1):
                yield RejectedRecord("Expected a positive integer work_id", clean(row.get("id")))
                continue
            yield TextRecord(
                clean(row.get("id")), clean(row.get("title")),
                language(row.get("language")) or "und", clean(row.get("text")),
                isbn(row.get("isbn")), clean(row.get("catalog_provider")) or None,
                clean(row.get("edition_id")) or None,
                work_id, clean(row.get("source_url")) or None, row.get("is_excerpt") is True,
            )


class JSONReviews:
    def __init__(self, provider):
        self.provider = provider

    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            try:
                if self.provider == "goodreads":
                    yield ReviewRecord(
                        clean(row.get("review_id")), clean(row.get("review_text")),
                        clean(row.get("book_id")) or None, language(row.get("language")),
                        float(row["rating"]) if row.get("rating") else None,
                        reviewed_at=datetime.strptime(
                            row["date_added"], "%a %b %d %H:%M:%S %z %Y"
                        ) if row.get("date_added") else None,
                    )
                elif self.provider == "amazon-books":
                    key = clean(row.get("parent_asin") or row.get("asin"))
                    fingerprint = json.dumps(
                        {key: value for key, value in row.items() if key != "catalog_work_id"},
                        sort_keys=True, ensure_ascii=False,
                    )
                    target = row.get("catalog_work_id")
                    if target is not None and (type(target) is not int or target < 1):
                        yield RejectedRecord("Expected a positive catalog_work_id")
                        continue
                    timestamp = row.get("timestamp")
                    yield ReviewRecord(
                        sha256(fingerprint.encode()).hexdigest(), clean(row.get("text")),
                        key or None, language(row.get("language")),
                        float(row["rating"]) if row.get("rating") is not None else None,
                        clean(row.get("title")) or None,
                        datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc) if timestamp else None,
                        target,
                    )
                elif clean(row.get("domain")).lower() in {"book", "books"}:
                    split = re.match(r"^(train|validation|test|unlabeled)(?:[-.]|$)", path.name)
                    body = clean(row.get("text"))
                    key = clean(row.get("id"))
                    if key and split:
                        key = f"{split[1]}:{key}"
                    elif body:
                        key = sha256(f"{key}:{body}".encode()).hexdigest()
                    yield ReviewRecord(
                        key, body, None,
                        language(row.get("language")),
                        float(row["rating"]) if row.get("rating") is not None else None,
                        clean(row.get("title")) or None,
                    )
                else:
                    yield RejectedRecord("Outside the Books domain")
            except (ValueError, TypeError, OverflowError, OSError):
                yield RejectedRecord("Invalid review fields", clean(row.get("review_id")) or None)


@dataclass(frozen=True)
class SourceSpec:
    provider: str
    adapter: CatalogSource | TextSource | ReviewSource
    kind: str
    approval_required: bool = False


SOURCES = {
    "openlibrary-works": SourceSpec("openlibrary", OpenLibrary(editions=False), "catalog"),
    "openlibrary-editions": SourceSpec("openlibrary", OpenLibrary(editions=True), "catalog"),
    "gutenberg-catalog": SourceSpec("gutenberg", GutenbergCatalog(), "catalog"),
    "goodreads-catalog": SourceSpec("goodreads", GoodreadsCatalog(), "catalog", True),
    "amazon-books-catalog": SourceSpec("amazon-books", AmazonCatalog(), "catalog", True),
    "eltec-rom": SourceSpec("eltec-rom", ELTeC("ro"), "text"),
    "eltec-eng": SourceSpec("eltec-eng", ELTeC("en"), "text"),
    "gutenberg-text": SourceSpec("gutenberg", TranscribedJSONL(), "text", True),
    "wikisource-text": SourceSpec("wikisource", TranscribedJSONL(), "text", True),
    "lumro-text": SourceSpec("lumro", TranscribedJSONL(), "text", True),
    "pop-lite-text": SourceSpec("pop-lite", TranscribedJSONL(), "text", True),
    "goodreads-reviews": SourceSpec("goodreads", JSONReviews("goodreads"), "reviews", True),
    "amazon-books-reviews": SourceSpec("amazon-books", JSONReviews("amazon-books"), "reviews", True),
    "goodreads-paired-reviews": SourceSpec("goodreads", JSONReviews("goodreads"), "reviews", True),
    "amazon-books-paired-reviews": SourceSpec("amazon-books", JSONReviews("amazon-books"), "reviews", True),
    "roit-xmasa": SourceSpec("roit-xmasa", JSONReviews("roit-xmasa"), "reviews", True),
}
