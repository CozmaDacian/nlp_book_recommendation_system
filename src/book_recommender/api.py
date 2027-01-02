"""Local catalog API for books, full text, and reviews."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, PositiveInt
from .database.recommendations import descriptions
from .recommend import RANKER_VERSION, rank_works
from sqlalchemy import Text, cast, func, literal, or_, select
from sqlalchemy.dialects.postgresql import JSONB, JSONPATH

from .constants import (
    LITERARY_PROFILE_VERSION,
    BGE_MODEL, BOOK_LABEL_FIELDS, CATALOG_LABEL_FIELDS, LOCAL_HOSTS, MAX_PAGE_SIZE,
    MAX_QUERY_LENGTH, PAGE_SIZE, REVIEW_USES,
)
from .database.database import create_database_engine
from .database.models import Edition, Work
from .database.platform import book_details, book_links, documents, embeddings_bge_m3, literary_profiles, passages, releases, reviews

from .embeddings import BGEEmbedder, EmbeddingServiceError, current_build, encode_checked
from .collection.sources import language
from .themes import VERSION as THEME_PROFILE_VERSION

Limit = Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)]
embedder = BGEEmbedder()


@asynccontextmanager
async def lifespan(app):
    app.state.engine = create_database_engine()
    try:
        yield
    finally:
        app.state.engine.dispose()


app = FastAPI(title="Book research API", version="2", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)


def connection(request: Request):
    with request.app.state.engine.connect() as conn:
        yield conn


Database = Annotated[object, Depends(connection)]


def book_rows():
    languages = select(func.array_agg(func.distinct(Edition.language_code))).where(
        Edition.work_id == Work.id, Edition.language_code.is_not(None),
    ).correlate(Work).scalar_subquery()
    has_text = select(Edition.id).join(documents, documents.c.edition_id == Edition.id).where(
        Edition.work_id == Work.id,
    ).correlate(Work).exists()
    return select(
        Work.id, Work.title, book_details.c.authors, book_details.c.year,
        book_details.c.year_kind, book_details.c.annotations, book_details.c.manual_annotations,
        languages.label("languages"), has_text.label("has_text"),
    ).outerjoin(book_details, book_details.c.work_id == Work.id)


def book_item(row):
    item = dict(row)
    source = item.pop("annotations") or {}
    manual = item.pop("manual_annotations") or {}
    for field in BOOK_LABEL_FIELDS:
        grouped = [label for origin in source.values() for label in origin.get(field, [])]
        item[field] = sorted(set(grouped + manual.get(field, [])), key=str.casefold)
    item["authors"] = item["authors"] or []
    item["languages"] = item["languages"] or []
    return item


def page(rows, limit, convert=dict):
    items = [convert(row) for row in rows[:limit]]
    return {"items": items, "next_cursor": items[-1]["id"] if len(rows) > limit else None}


def label_values(field):
    source = func.jsonb_path_query_array(book_details.c.annotations, cast(f"$.*.{field}[*]", JSONPATH))
    manual = func.coalesce(book_details.c.manual_annotations[field], literal([], type_=JSONB))
    return func.jsonb_array_elements_text(source.op("||")(manual)).column_valued(joins_implicitly=True)


def has_label(field, label):
    value = label_values(field)
    return select(1).where(
        func.lower(func.btrim(value)) == func.lower(label.strip()),
    ).correlate(book_details).exists()


def page_books(conn, stmt, limit):
    rows = conn.execute(stmt.order_by(Work.id).limit(limit + 1)).mappings().all()
    return page(rows, limit, book_item)


def book_filters(author, year, lang, genre, theme):
    filters = []
    if author:
        filters.append(cast(book_details.c.authors, Text).icontains(author, autoescape=True))
    if year is not None:
        filters.append(book_details.c.year == year)
    if lang:
        filters.append(select(Edition.id).where(
            Edition.work_id == Work.id, Edition.language_code == lang,
        ).correlate(Work).exists())
    for kind, label in (("genres", genre), ("themes", theme)):
        if label:
            filters.append(has_label(kind, label))
    return filters


@app.get("/health")
def health():
    return {"status": "ready"}


@app.get("/v1/labels")
def catalog_labels(conn: Database) -> dict[str, list[str]]:
    """List the distinct genres and themes currently used in the catalog."""
    catalog = {}
    for field in CATALOG_LABEL_FIELDS:
        value = func.btrim(label_values(field))
        normalized = func.lower(value)
        stmt = select(func.min(value.collate("C"))).select_from(book_details).where(value != "").group_by(
            normalized,
        ).order_by(normalized)
        catalog[field] = list(conn.execute(stmt).scalars())
    return catalog


@app.get("/v1/genres/{genre:path}/books")
def books_by_genre(
    genre: str, conn: Database, limit: Limit = PAGE_SIZE,
    after: Annotated[int, Query(ge=0)] = 0,
):
    """Browse books with the specified genre, ignoring letter case."""
    if not genre.strip():
        raise HTTPException(422, "Enter a genre")
    stmt = book_rows().where(Work.id > after, has_label("genres", genre))
    return page_books(conn, stmt, limit)


@app.get("/v1/books")
def books(
    conn: Database, q: Annotated[str | None, Query(max_length=MAX_QUERY_LENGTH)] = None,
    mode: Literal["keyword", "semantic"] = "keyword", author: str | None = None,
    year: int | None = None, lang: str | None = None, genre: str | None = None,
    theme: str | None = None, limit: Limit = PAGE_SIZE,
    after: Annotated[int, Query(ge=0)] = 0,
):
    query = (q or "").strip()
    lang = language(lang)
    filters = book_filters(author, year, lang, genre, theme)
    if mode == "semantic":
        if not query or after:
            raise HTTPException(422, "Semantic search requires a query and returns one ranked page")
        return semantic_books(conn, query, lang, filters, limit)
    stmt = book_rows().where(Work.id > after, *filters)
    if query:
        stmt = stmt.where(or_(
            Work.title.icontains(query, autoescape=True),
            cast(book_details.c.authors, Text).icontains(query, autoescape=True),
            cast(book_details.c.annotations, Text).icontains(query, autoescape=True),
            cast(book_details.c.manual_annotations, Text).icontains(query, autoescape=True),
        ))
    return page_books(conn, stmt, limit)


def semantic_books(conn, query, lang, filters, limit):
    build = current_build(conn, BGE_MODEL)
    if build is None:
        raise HTTPException(503, "No BGE-M3 passage build is available")
    try:
        embedding = encode_checked(embedder, BGE_MODEL, build.model_revision, [query], query=True)[0]
    except (EmbeddingServiceError, ValueError):
        raise HTTPException(503, "BGE-M3 is unavailable. Keyword search is available.") from None
    distance = embeddings_bge_m3.c.embedding.cosine_distance(embedding)
    candidates = select(
        Edition.work_id, passages.c.body.label("excerpt"), distance.label("distance"),
        func.row_number().over(
            partition_by=Edition.work_id, order_by=(distance, passages.c.id),
        ).label("rank"),
    ).select_from(embeddings_bge_m3).join(
        passages, passages.c.id == embeddings_bge_m3.c.passage_id,
    ).join(documents, documents.c.id == passages.c.document_id).join(
        Edition, Edition.id == documents.c.edition_id,
    ).where(embeddings_bge_m3.c.build_id == build.id)
    if lang:
        candidates = candidates.where(documents.c.language_code == lang)
    if filters:
        eligible = select(Work.id).outerjoin(book_details, book_details.c.work_id == Work.id).where(*filters)
        candidates = candidates.where(Edition.work_id.in_(eligible))
    ranked = candidates.subquery()
    top = select(ranked).where(ranked.c.rank == 1).order_by(
        ranked.c.distance, ranked.c.work_id,
    ).limit(limit).subquery()
    rows = conn.execute(book_rows().join(top, Work.id == top.c.work_id).add_columns(
        top.c.excerpt, top.c.distance,
    ).order_by(top.c.distance, Work.id)).mappings()
    return {"items": [book_item(row) for row in rows], "next_cursor": None}


@app.get("/v1/books/{book_id}")
def book(book_id: int, conn: Database):
    row = conn.execute(book_rows().where(Work.id == book_id)).mappings().one_or_none()
    if row is None:
        raise HTTPException(404, "Book not found")
    visible = conn.execute(select(
        descriptions.c.body.label("text"), descriptions.c.language_code.label("language"),
        releases.c.provider.label("source"), descriptions.c.edition_id,
    ).join(releases, releases.c.id == descriptions.c.release_id).where(
        descriptions.c.work_id == book_id, descriptions.c.display_allowed.is_(True)
    ).order_by(descriptions.c.release_id.desc(), descriptions.c.external_id)).mappings()
    return {**book_item(row), "descriptions": [dict(item) for item in visible]}


class RecommendationRequest(BaseModel):
    liked_ids: list[PositiveInt] = Field(min_length=1, max_length=10)
    excluded_ids: list[PositiveInt] = Field(default_factory=list, max_length=500)
    lang: str | None = Field(default=None, max_length=32)
    genre: str | None = Field(default=None, max_length=150)
    limit: int = Field(default=10, ge=1, le=50)


@app.post("/v1/recommendations")
def recommendations(request: RecommendationRequest, conn: Database):
    return recommended_books(conn, request)


@app.get("/v1/books/{book_id}/similar")
def similar_books(
    book_id: Annotated[int, Path(gt=0)], conn: Database, lang: str | None = None,
    genre: str | None = None, limit: Annotated[int, Query(ge=1, le=50)] = 10,
):
    return recommended_books(conn, RecommendationRequest(
        liked_ids=[book_id], lang=lang, genre=genre, limit=limit
    ))


def recommended_books(conn, request):
    liked = set(request.liked_ids)
    seeds = [book_item(row) for row in conn.execute(
        book_rows().where(Work.id.in_(liked))
    ).mappings()]
    if len(seeds) != len(liked):
        raise HTTPException(404, "A liked book was not found")
    lang = language(request.lang)
    filters = book_filters(None, None, lang, request.genre, None)
    candidates = [book_item(row) for row in conn.execute(
        book_rows().where(Work.id.not_in(liked.union(request.excluded_ids)), *filters)
    ).mappings()]
    return {"ranker_version": RANKER_VERSION, "items": rank_works(
        conn, seeds, candidates, lang, request.limit
    )}


@app.get("/v1/books/{book_id}/text")
def book_text(book_id: int, conn: Database, lang: str | None = None):
    stmt = select(documents.c.id, documents.c.language_code, documents.c.is_excerpt).join(
        Edition, documents.c.edition_id == Edition.id,
    ).where(Edition.work_id == book_id)
    if lang:
        stmt = stmt.where(documents.c.language_code == language(lang))
    document = conn.execute(stmt.order_by(documents.c.is_excerpt, documents.c.id.desc()).limit(1)).one_or_none()
    if document is None:
        raise HTTPException(404, "No digitized text is available for this book and language")
    chunks = conn.execute(select(passages.c.start_char, passages.c.end_char, passages.c.body).where(
        passages.c.document_id == document.id,
    ).order_by(passages.c.ordinal))
    parts = []
    end = 0
    for chunk in chunks:
        if chunk.start_char > end:
            raise HTTPException(500, "The stored text has a missing passage")
        parts.append(chunk.body[max(0, end - chunk.start_char):])
        end = max(end, chunk.end_char)
    return {"book_id": book_id, "language": document.language_code,
            "is_excerpt": document.is_excerpt, "text": "".join(parts)}


@app.get("/v1/books/{book_id}/themes")
def book_themes(book_id: int, conn: Database, lang: str | None = None, include_vectors: bool = False):
    row = conn.execute(book_rows().where(Work.id == book_id)).mappings().one_or_none()
    if row is None:
        raise HTTPException(404, "Book not found")
    columns = [literary_profiles.c.result, documents.c.id.label("document_id")]
    if include_vectors:
        columns.append(literary_profiles.c.theme_vector)
    stmt = select(*columns).select_from(literary_profiles).join(
        documents, documents.c.id == literary_profiles.c.document_id
    ).join(Edition, Edition.id == documents.c.edition_id).where(
        Edition.work_id == book_id, literary_profiles.c.version == THEME_PROFILE_VERSION
    ).distinct(documents.c.language_code).order_by(
        documents.c.language_code, documents.c.is_excerpt, documents.c.id.desc()
    )
    if lang:
        stmt = stmt.where(documents.c.language_code == language(lang))
    profiles = []
    for item in conn.execute(stmt).mappings():
        result = {**item["result"], "document_id": item["document_id"]}
        if include_vectors:
            vector = item["theme_vector"]
            result["theme_vector"] = list(vector) if vector is not None else None
        profiles.append(result)
    return {"book_id": book_id, "catalog_themes": book_item(row)["themes"],
            "profile_version": THEME_PROFILE_VERSION, "profiles": profiles}


@app.get("/v1/books/{book_id}/literary-profile")
def literary_profile(book_id: int, conn: Database, lang: str | None = None, include_vectors: bool = False):
    stmt = select(literary_profiles).join(documents, documents.c.id == literary_profiles.c.document_id).join(
        Edition, Edition.id == documents.c.edition_id,
    ).where(Edition.work_id == book_id, literary_profiles.c.version == LITERARY_PROFILE_VERSION)
    if lang:
        stmt = stmt.where(documents.c.language_code == language(lang))
    row = conn.execute(stmt.order_by(documents.c.id.desc()).limit(1)).mappings().one_or_none()
    if row is None:
        raise HTTPException(404, "No literary profile for this book and language")
    result = {**row["result"], "profile_version": row["version"]}
    for field in ("style_vector", "theme_vector"):
        vector = row[field]
        result[f"{field}_dimensions"] = len(vector) if vector is not None else None
        if include_vectors:
            result[field] = list(vector) if vector is not None else None
    return result


@app.get("/v1/books/{book_id}/links")
def links_for_book(
    book_id: int, conn: Database, kind: Literal["reference", "text"] | None = None,
    lang: str | None = None, limit: Limit = PAGE_SIZE,
    after: Annotated[int, Query(ge=0)] = 0,
):
    """List saved research references and book or chapter text links."""
    if conn.execute(select(Work.id).where(Work.id == book_id)).scalar_one_or_none() is None:
        raise HTTPException(404, "Book not found")
    stmt = select(
        book_links.c.id, book_links.c.source, book_links.c.kind, book_links.c.scope,
        book_links.c.language_code.label("language"), book_links.c.url, book_links.c.revision,
        book_links.c.verification,
    ).where(book_links.c.work_id == book_id, book_links.c.id > after)
    if kind:
        stmt = stmt.where(book_links.c.kind == kind)
    if lang:
        stmt = stmt.where(book_links.c.language_code == language(lang))
    rows = conn.execute(stmt.order_by(book_links.c.id).limit(limit + 1)).mappings().all()
    return {"book_id": book_id, **page(rows, limit)}


@app.get("/v1/reviews")
def list_reviews(
    conn: Database, book_id: int | None = None, lang: str | None = None,
    source: str | None = None, linked: bool | None = None, limit: Limit = PAGE_SIZE,
    after: Annotated[int, Query(ge=0)] = 0,
):
    stmt = select(
        reviews.c.id, reviews.c.work_id.label("book_id"), reviews.c.body.label("text"),
        reviews.c.rating, reviews.c.language_code.label("language"), reviews.c.provider.label("source"),
    ).join(releases, reviews.c.release_id == releases.c.id).where(
        reviews.c.id > after, releases.c.review_use.in_(REVIEW_USES),
    )
    if book_id is not None:
        stmt = stmt.where(reviews.c.work_id == book_id)
    if lang:
        stmt = stmt.where(reviews.c.language_code == language(lang))
    if source:
        stmt = stmt.where(reviews.c.provider == source)
    if linked is not None:
        stmt = stmt.where(reviews.c.work_id.is_not(None) if linked else reviews.c.work_id.is_(None))
    return page(conn.execute(stmt.order_by(reviews.c.id).limit(limit + 1)).mappings().all(), limit)
