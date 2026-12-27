
"""Model contracts, vector builds, and exact or indexed retrieval."""

from collections.abc import Sequence
from math import isfinite
from os import environ
from threading import Lock
from typing import Protocol

from sqlalchemy import func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as upsert

from .constants import (
    BGE_DIMENSIONS, BGE_MAX_TOKENS, BGE_MODEL, BGE_REPOSITORY, BGE_REVISION, PREPROCESSING_VERSION,
)
from .database.models import Edition
from .database.platform import active_builds, builds, documents, passages, vectors
from .jobs import checkpoint, enqueue, finish, lock_claim, now


class Embedder(Protocol):
    def encode(self, model: str, revision: str, texts: Sequence[str], *, query: bool):
        """Return one normalized dense vector per input string."""


class EmbeddingServiceError(RuntimeError):
    pass


class BGEEmbedder:
    def __init__(self):
        self.lock = Lock()
        self.loaded = None

    def encode(self, model, revision, texts, *, query):
        if model != BGE_MODEL or revision != BGE_REVISION:
            raise EmbeddingServiceError("The stored vectors use an incompatible model revision")
        # BGE-M3 uses the same text preparation for queries and passages.
        with self.lock:
            try:
                if self.loaded is None:
                    import torch
                    from transformers import AutoModel, AutoTokenizer

                    device = environ.get("EMBEDDING_DEVICE") or (
                        "cuda" if torch.cuda.is_available() else "cpu"
                    )
                    local_model = environ.get("BGE_MODEL_DIR")
                    model_path = local_model or BGE_REPOSITORY
                    model_options = (
                        {"local_files_only": True} if local_model else {"revision": BGE_REVISION}
                    )
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_path, trust_remote_code=False, **model_options,
                    )
                    encoder = AutoModel.from_pretrained(
                        model_path, trust_remote_code=False, **model_options,
                        weights_only=True, use_safetensors=False,
                        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    ).to(device).eval()
                    self.loaded = torch, tokenizer, encoder, device
                torch, tokenizer, encoder, device = self.loaded
                batch = tokenizer(
                    list(texts), truncation=True, max_length=BGE_MAX_TOKENS,
                    padding=True, return_tensors="pt",
                ).to(device)
                with torch.inference_mode():
                    pooled = encoder(**batch).last_hidden_state[:, 0].float()
                    return torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().tolist()
            except Exception as error:
                raise EmbeddingServiceError("BGE-M3 could not encode the text") from error


def encode_checked(embedder, model, revision, texts, *, query):
    if model != BGE_MODEL:
        raise ValueError(f"{model} is not available in the local app")
    values = embedder.encode(model, revision, texts, query=query)
    if len(values) != len(texts) or any(
        len(vector) != BGE_DIMENSIONS or not any(vector) or not all(isfinite(x) for x in vector)
        for vector in values
    ):
        raise ValueError(f"{model} returned invalid vectors")
    return values


def enqueue_build(conn, model):
    if model != BGE_MODEL:
        raise ValueError(f"{model} is not available in the local app")
    cutoff = conn.execute(select(func.coalesce(func.max(passages.c.id), 0))).scalar_one()
    if not cutoff:
        raise ValueError("Import book passages before building embeddings")
    key = f"embed:{model}:{BGE_REVISION}:{PREPROCESSING_VERSION}:{cutoff}"
    return enqueue(conn, "embed", {
        "model": model, "revision": BGE_REVISION,
        "preprocessing_version": PREPROCESSING_VERSION, "cutoff": cutoff,
    }, key)


def run_build(engine, job, embedder, batch_size):
    model, revision = job.payload["model"], job.payload["revision"]
    cutoff = job.payload["cutoff"]
    vector_table = vectors[model]
    with engine.begin() as conn:
        lock_claim(conn, job)
        conn.execute(upsert(builds).values(
            job_id=job.id, model=model, model_revision=revision, passage_limit=cutoff,
        ).on_conflict_do_nothing(index_elements=[builds.c.job_id]))
        build_id = conn.execute(select(builds.c.id).where(builds.c.job_id == job.id)).scalar_one()
    cursor, count = job.next_row, job.counts.get("embedded", 0)
    while True:
        with engine.connect() as conn:
            rows = conn.execute(
                select(passages.c.id, passages.c.body)
                .where(passages.c.id > cursor, passages.c.id <= cutoff)
                .order_by(passages.c.id).limit(batch_size)
            ).all()
        if not rows:
            break
        vectors_batch = encode_checked(
            embedder, model, revision, [row.body for row in rows], query=False
        )
        with engine.begin() as conn:
            lock_claim(conn, job)
            conn.execute(insert(vector_table), [
                {"build_id": build_id, "passage_id": row.id, "embedding": vector}
                for row, vector in zip(rows, vectors_batch, strict=True)
            ])
            cursor, count = rows[-1].id, count + len(rows)
            checkpoint(conn, job, cursor, {"embedded": count})
    with engine.begin() as conn:
        lock_claim(conn, job)
        expected = conn.execute(select(func.count()).select_from(passages).where(
            passages.c.id <= cutoff
        )).scalar_one()
        actual = conn.execute(select(func.count()).select_from(vector_table).where(
            vector_table.c.build_id == build_id
        )).scalar_one()
        if expected != actual:
            raise ValueError("Embedding build does not cover its passage snapshot")
        conn.execute(update(builds).where(builds.c.id == build_id).values(completed_at=now()))
        stmt = upsert(active_builds).values(model=model, build_id=build_id)
        conn.execute(stmt.on_conflict_do_update(
            index_elements=[active_builds.c.model], set_={"build_id": build_id},
            where=active_builds.c.build_id < build_id,
        ))
        finish(conn, job)


def current_build(conn, model):
    return conn.execute(
        select(builds).join(active_builds, active_builds.c.build_id == builds.c.id).where(
            active_builds.c.model == model, builds.c.completed_at.is_not(None)
        )
    ).mappings().one_or_none()


def retrieve(conn, build, embedding, limit, lang=None):
    # Approximate scans can continue looking when a language filter removes candidates.
    conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
    table = vectors[build.model]
    distance = table.c.embedding.cosine_distance(embedding)
    stmt = (
        select(passages.c.id.label("passage_id"), Edition.work_id, documents.c.edition_id,
               documents.c.language_code, documents.c.title, passages.c.body,
               passages.c.start_char, passages.c.end_char, distance.label("distance"))
        .select_from(table.join(passages, table.c.passage_id == passages.c.id)
                     .join(documents, passages.c.document_id == documents.c.id)
                     .join(Edition, documents.c.edition_id == Edition.id))
        .where(table.c.build_id == build.id)
        .order_by(distance).limit(limit)
    )
    if lang:
        stmt = stmt.where(documents.c.language_code == lang)
    return list(conn.execute(stmt).mappings())
