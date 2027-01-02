"""Rank works using their stored book passages and catalog labels."""

from collections import defaultdict

from sqlalchemy import func, select

from .constants import BGE_MODEL
from .database.models import Edition
from .database.platform import documents, embeddings_bge_m3, passages
from .embeddings import current_build

RANKER_VERSION = "passages-and-labels-v1"
CANDIDATE_LIMIT = 100


def dense_rank(conn, liked_ids, eligible_ids, lang):
    build = current_build(conn, BGE_MODEL)
    if build is None:
        return []
    vectors = embeddings_bge_m3
    work_id = Edition.work_id
    source = vectors.join(passages, vectors.c.passage_id == passages.c.id).join(
        documents, documents.c.id == passages.c.document_id
    ).join(Edition, Edition.id == documents.c.edition_id)
    seed_vectors = select(
        func.avg(func.l2_normalize(vectors.c.embedding)).label("embedding")
    ).select_from(source).where(
        vectors.c.build_id == build.id, work_id.in_(liked_ids)
    ).group_by(work_id).subquery()
    # Each liked book contributes once regardless of its passage count.
    seed = select(func.avg(func.l2_normalize(seed_vectors.c.embedding))).scalar_subquery()
    candidate = select(
        work_id.label("work_id"),
        func.avg(func.l2_normalize(vectors.c.embedding)).label("embedding"),
    ).select_from(source).where(vectors.c.build_id == build.id, work_id.in_(eligible_ids))
    if lang:
        candidate = candidate.where(documents.c.language_code == lang)
    pooled = candidate.group_by(work_id).subquery()
    distance = pooled.c.embedding.op("<=>")(seed)
    return list(conn.execute(
        select(pooled.c.work_id).where(distance.is_not(None), distance < 1)
        .order_by(distance, pooled.c.work_id).limit(CANDIDATE_LIMIT)
    ).scalars())


def rank_works(conn, seed_books, candidates, lang, limit):
    books = {book["id"]: book for book in candidates}
    if not books:
        return []
    seed_themes = {label.casefold() for book in seed_books for label in book["themes"]}
    seed_genres = {label.casefold() for book in seed_books for label in book["genres"]}
    lexical = []
    reasons = defaultdict(list)
    for book_id, book in books.items():
        themes = [label for label in book["themes"] if label.casefold() in seed_themes]
        genres = [label for label in book["genres"] if label.casefold() in seed_genres]
        if themes or genres:
            lexical.append((-(2 * len(themes) + len(genres)), book_id))
            reasons[book_id].extend(
                [{"kind": "shared_theme", "label": label} for label in themes]
                + [{"kind": "shared_genre", "label": label} for label in genres]
            )
    dense = dense_rank(conn, [book["id"] for book in seed_books], list(books), lang)
    for book_id in dense:
        reasons[book_id].insert(0, {"kind": "similar_book_passages"})
    scores = defaultdict(float)
    for ranking in (dense, [book_id for _, book_id in sorted(lexical)[:CANDIDATE_LIMIT]]):
        for rank, book_id in enumerate(ranking, start=1):
            scores[book_id] += 1 / (60 + rank)
    ranked = sorted(scores, key=lambda book_id: (-scores[book_id], book_id))
    return [
        {**books[book_id], "reasons": reasons[book_id]}
        for book_id in ranked[:limit]
    ]
