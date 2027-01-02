"""Normalize descriptions and research-only user interactions from local artifacts."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from .sources import RejectedRecord, clean, isbn, json_records, language


@dataclass(frozen=True)
class DescriptionRecord:
    external_id: str
    book_id: str
    isbn: str | None
    language: str | None
    body: str
    display_allowed: bool


@dataclass(frozen=True)
class InteractionRecord:
    external_id: str
    book_id: str
    isbn: str | None
    reader_id: str
    occurred_at: datetime | None
    rating: float


class DescriptionSource:
    def __init__(self, *, goodreads=False):
        self.goodreads = goodreads

    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            key = clean(row.get("book_id"))
            body = clean(row.get("description"))
            if not body and self.goodreads:
                continue
            yield DescriptionRecord(
                clean(row.get("id")) or key, key, isbn(row.get("isbn13") or row.get("isbn")),
                language(row.get("language_code") or row.get("language")), body,
                not self.goodreads and row.get("display_allowed") is True,
            )


class InteractionSource:
    def __init__(self, *, goodreads=False):
        self.goodreads = goodreads

    def records(self, path):
        for row in json_records(path):
            if isinstance(row, RejectedRecord):
                yield row
                continue
            key = clean(row.get("review_id") if self.goodreads else row.get("id"))
            try:
                rating = float(row["rating"])
                if not isfinite(rating) or not 1 <= rating <= 5:
                    raise ValueError
                dates = (row.get("date_added"), row.get("date_updated")) if self.goodreads else (row.get("occurred_at"),)
                parsed = [self.parse_date(raw) for raw in dates if raw]
                if any(value.utcoffset() is None for value in parsed):
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                yield RejectedRecord("Invalid interaction rating or timestamp", key)
                continue
            yield InteractionRecord(
                key, clean(row.get("book_id")), isbn(row.get("isbn")),
                clean(row.get("user_id")), max(parsed, default=None), rating,
            )

    def parse_date(self, raw):
        if self.goodreads:
            return datetime.strptime(raw, "%a %b %d %H:%M:%S %z %Y")
        return datetime.fromisoformat(raw)
