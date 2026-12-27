"""Export bounded catalog samples and persist their separately encoded profiles."""
import argparse
import json

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from .constants import BGE_MODEL, BGE_REVISION
from .db.database import create_database_engine
from .db.models import Edition
from .db.platform import documents, literary_profiles, passages
from .embeddings import BGEEmbedder, encode_checked
from .ingest import artifact_path
from .literary_core import PROFILE_VERSION


def samples(conn):
    rows = conn.execute(text("""
        WITH reviewed AS (SELECT DISTINCT work_id FROM book_reviews WHERE work_id IS NOT NULL),
        canonical AS (
            SELECT DISTINCT ON (e.work_id,d.language_code) e.work_id,d.id,d.title,
                   d.language_code AS lang,r.work_id IS NOT NULL AS reviewed
            FROM text_documents d JOIN editions e ON e.id=d.edition_id
            LEFT JOIN reviewed r ON r.work_id=e.work_id
            WHERE d.language_code IN ('ro','en') ORDER BY e.work_id,d.language_code,d.id DESC
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY lang ORDER BY reviewed DESC,
                CASE WHEN work_id IN (45,71,76,102,120,120098) THEN 0 ELSE 1 END, work_id) AS rank
            FROM canonical
        )
        SELECT work_id,id,title,lang,reviewed FROM ranked WHERE rank <= 6 ORDER BY lang,rank
    """)).mappings().all()
    result = []
    for row in rows:
        ordered = conn.execute(select(passages.c.id, passages.c.body).where(
            passages.c.document_id == row["id"],
        ).order_by(passages.c.ordinal)).all()
        indexes = sorted({len(ordered) // 5, len(ordered) * 3 // 5}) if ordered else []
        result.append({**row, "passages": [
            {"id": ordered[i].id, "body": " ".join(ordered[i].body.split()[:180])}
            for i in indexes
        ]})
    return result


def persist(engine, file_path):
    rows = json.loads(file_path.read_text(encoding="utf-8"))["profiles"]
    embedder = BGEEmbedder()
    prepared = []
    for row in rows:
        theme_names = [label["label"] for label in row["labels"] if label["kind"] == "theme"]
        theme_vector = None
        if theme_names:
            theme_vector = encode_checked(embedder, BGE_MODEL, BGE_REVISION,
                                          [", ".join(theme_names)], query=False)[0]
        profile = {key: value for key, value in row.items() if key != "style_vector"}
        if theme_vector is not None:
            profile["theme_model"] = BGE_MODEL
            profile["theme_model_revision"] = BGE_REVISION
        prepared.append(dict(document_id=row["document_id"], version=PROFILE_VERSION, result=profile,
                             style_vector=row["style_vector"], theme_vector=theme_vector))
    with engine.begin() as conn:
        for item in prepared:
            identity = conn.execute(select(Edition.work_id, documents.c.language_code).join(
                documents, documents.c.edition_id == Edition.id,
            ).where(documents.c.id == item["document_id"])).one()
            if tuple(identity) != (item["result"]["book_id"], item["result"]["language"]):
                raise ValueError("Profile document does not belong to the requested work and language")
            stmt = insert(literary_profiles).values(**item)
            conn.execute(stmt.on_conflict_do_update(
                index_elements=[literary_profiles.c.document_id, literary_profiles.c.version],
                set_={field: stmt.excluded[field] for field in ("result", "style_vector", "theme_vector")},
            ))
    return {"profiles": len(prepared), "style_vectors": sum(x["style_vector"] is not None for x in prepared),
            "theme_vectors": sum(x["theme_vector"] is not None for x in prepared)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "persist"])
    parser.add_argument("artifact", nargs="?")
    args = parser.parse_args()
    engine = create_database_engine()
    try:
        if args.command == "sample":
            with engine.connect() as conn:
                result = samples(conn)
        else:
            if not args.artifact:
                parser.error("persist requires an artifact under DATA_DIR")
            result = persist(engine, artifact_path(args.artifact))
        print(json.dumps(result, ensure_ascii=False))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
