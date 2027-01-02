"""Infer bilingual theme labels from representative book passages."""

from math import isfinite, sqrt
from os import environ

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from .constants import BGE_MODEL, BGE_REVISION
from .database.platform import documents, literary_profiles, passages
from .embeddings import EmbeddingServiceError, encode_checked
from .jobs import checkpoint, enqueue, finish, lock_claim

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
VERSION = "book-themes-v1"
LABELS = {
    "family": ("family relationships", "relațiile de familie"),
    "identity": ("identity and belonging", "identitatea și apartenența"),
    "love": ("love and desire", "iubirea și dorința"),
    "loss": ("grief and loss", "doliul și pierderea"),
    "power": ("power and social class", "puterea și clasa socială"),
    "injustice": ("injustice and oppression", "nedreptatea și opresiunea"),
    "war": ("war and its aftermath", "războiul și urmările sale"),
    "migration": ("migration and exile", "migrația și exilul"),
    "maturation": ("coming of age", "maturizarea"),
    "faith": ("faith and doubt", "credința și îndoiala"),
    "nature": ("human relationships with nature", "relația oamenilor cu natura"),
    "friendship": ("friendship and loyalty", "prietenia și loialitatea"),
    "freedom": ("freedom and constraint", "libertatea și constrângerea"),
    "memory": ("memory and the past", "memoria și trecutul"),
}
TEMPLATES = {"en": "This passage explores {}.", "ro": "Acest fragment explorează {}."}
MAX_PASSAGES = 8
MIN_SCORE = 0.75


class ThemeClassifier:
    def __init__(self):
        self.pipeline = None

    def scores(self, texts, language, labels, *, template=None):
        try:
            if self.pipeline is None:
                import torch
                from transformers import pipeline

                local_model = environ.get("THEME_MODEL_DIR")
                model_options = {} if local_model else {"revision": REVISION}
                self.pipeline = pipeline(
                    "zero-shot-classification", model=local_model or MODEL, **model_options,
                    device=0 if torch.cuda.is_available() else -1, trust_remote_code=False,
                    model_kwargs={"use_safetensors": True},
                )
            return self.pipeline(
                texts, candidate_labels=labels, hypothesis_template=template or TEMPLATES[language],
                multi_label=True, batch_size=8,
            )
        except (OSError, RuntimeError) as error:
            raise EmbeddingServiceError("The Hugging Face theme model is unavailable") from error


def profile(rows, language, classifier, embedder):
    candidates = {names[language == "ro"]: key for key, names in LABELS.items()}
    ranked = classifier.scores([row.body for row in rows], language, list(candidates))
    if len(ranked) != len(rows):
        raise ValueError("The theme model returned an unexpected number of passages")
    labels = []
    for label, key in candidates.items():
        scores = []
        for row, output in zip(rows, ranked, strict=True):
            result = dict(zip(output["labels"], output["scores"], strict=True))
            if label not in result or not isfinite(result[label]) or not 0 <= result[label] <= 1:
                raise ValueError("The theme model returned an invalid score")
            if result[label] >= MIN_SCORE:
                scores.append((result[label], row.id))
        if len(scores) >= min(2, len(rows)):
            score = sum(value for value, _ in scores) / len(scores)
            labels.append({"id": key, "label": label, "score": round(score, 4),
                           "supporting_passage_ids": [passage_id for _, passage_id in scores]})
    labels = sorted(labels, key=lambda item: (-item["score"], item["id"]))[:5]
    supporting = {passage_id for label in labels for passage_id in label["supporting_passage_ids"]}
    vector = None
    if supporting:
        vectors = encode_checked(embedder, BGE_MODEL, BGE_REVISION,
                                 [row.body for row in rows if row.id in supporting], query=False)
        pooled = [sum(column) for column in zip(*vectors, strict=True)]
        norm = sqrt(sum(value * value for value in pooled))
        if norm:
            vector = [value / norm for value in pooled]
    return labels, vector


def enqueue_themes(conn):
    cutoff = conn.execute(select(func.max(documents.c.id))).scalar_one()
    if cutoff is None:
        raise ValueError("Import book texts before inferring themes")
    return enqueue(conn, "themes", {"cutoff": cutoff}, f"themes:{VERSION}:{REVISION}:{BGE_REVISION}:{cutoff}")


def sample_passages(conn, document_id):
    keys = list(conn.execute(select(passages.c.id).where(
        passages.c.document_id == document_id
    ).order_by(passages.c.ordinal)).scalars())
    # Adjacent corpus chunks overlap. Space samples across the whole document.
    if len(keys) > 2:
        keys = keys[::2]
    count = min(len(keys), MAX_PASSAGES)
    if count > 1:
        keys = [keys[index * (len(keys) - 1) // (count - 1)] for index in range(count)]
    return list(conn.execute(select(passages.c.id, passages.c.body).where(
        passages.c.id.in_(keys)
    ).order_by(passages.c.ordinal)))


def run_themes(engine, job, embedder, classifier):
    cursor = job.next_row
    counts = dict(job.counts)
    while True:
        with engine.connect() as conn:
            document = conn.execute(select(documents).where(
                documents.c.id > cursor, documents.c.id <= job.payload["cutoff"],
                documents.c.language_code.in_(TEMPLATES),
            ).order_by(documents.c.id).limit(1)).mappings().first()
            rows = sample_passages(conn, document.id) if document else []
        if document is None:
            break
        labels, vector = profile(rows, document.language_code, classifier, embedder) if rows else ([], None)
        with engine.begin() as conn:
            lock_claim(conn, job)
            statement = insert(literary_profiles).values(
                document_id=document.id, version=VERSION, theme_vector=vector,
                result={"themes": labels, "language": document.language_code,
                        "is_excerpt": document.is_excerpt, "passages_sampled": len(rows),
                        "theme_model": MODEL, "theme_model_revision": REVISION,
                        "embedding_model": BGE_MODEL, "embedding_revision": BGE_REVISION},
            )
            conn.execute(statement.on_conflict_do_update(
                index_elements=[literary_profiles.c.document_id, literary_profiles.c.version],
                set_={"result": statement.excluded.result, "theme_vector": statement.excluded.theme_vector},
            ))
            cursor = document.id
            counts["profiled"] = counts.get("profiled", 0) + 1
            counts["with_themes"] = counts.get("with_themes", 0) + bool(labels)
            checkpoint(conn, job, cursor, counts)
    with engine.begin() as conn:
        finish(conn, job)
