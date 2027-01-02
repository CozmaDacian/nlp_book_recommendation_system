
"""Local commands for dataset imports, annotations, and semantic search."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from hashlib import file_digest
import json
from statistics import median
from time import perf_counter

from sqlalchemy import select, text

from .book_links import import_book_links, seed_gutenberg_links
from .constants import BGE_MODEL, MAX_PAGE_SIZE, REVIEW_USES
from .database.database import create_database_engine
from .database.platform import jobs, vectors
from .embeddings import BGEEmbedder, current_build, encode_checked, enqueue_build, retrieve
from .audit import audit_summary, collect_audit
from .ingest import IMPORT_SOURCES, artifact_path, register
from .metadata import apply_annotations, backfill
from .collection.sources import json_records, language
from .themes import enqueue_themes
from .worker import process_one


def import_release(conn, args):
    with artifact_path(args.artifact).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    return register(conn, {
        "source": args.source, "version": args.version, "artifact": args.artifact,
        "sha256": checksum, "source_url": args.source_url, "terms_url": args.terms_url,
        "review_use": args.research_use,
    })


def create_index(engine, model):
    with engine.connect() as conn:
        build = current_build(conn, model)
        if build is None:
            raise ValueError("Build and activate this model first")
    table = vectors[model].name
    build_id = int(build.id)
    index_name = f"ix_{table}_build_{build_id}_cosine"
    started = perf_counter()
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        present = conn.execute(text("""
            SELECT i.indisvalid FROM pg_index i
            WHERE i.indexrelid = to_regclass(:index_name)
        """), {"index_name": index_name}).scalar_one_or_none()
        if present is False:
            conn.execute(text(f"DROP INDEX CONCURRENTLY {index_name}"))
        conn.execute(text(f"""
            CREATE INDEX CONCURRENTLY IF NOT EXISTS {index_name}
            ON {table} USING hnsw (embedding vector_cosine_ops)
            WHERE build_id = {build_id}
        """))
        size = conn.execute(
            text("SELECT pg_relation_size(to_regclass(:index_name))"), {"index_name": index_name}
        ).scalar_one()
    return {"build": build_id, "index": index_name, "bytes": size, "seconds": perf_counter() - started}


def evaluate(engine, args):
    with engine.connect() as conn:
        build = current_build(conn, BGE_MODEL)
    if build is None:
        raise ValueError("Build and activate this model first")
    reports = []
    embedder = BGEEmbedder()
    for test in json_records(artifact_path(args.cases)):
        if not isinstance(test, dict) or not test.get("query") or not test.get("expected_work_ids"):
            raise ValueError("Every evaluation case needs a query and a list of expected_work_ids")
        encoded = encode_checked(
            embedder, BGE_MODEL, build.model_revision, [test["query"]], query=True
        )[0]
        durations, results = {}, {}
        for mode in ("exact", "planner"):
            with engine.begin() as conn:
                if mode == "exact":
                    conn.execute(text("SET LOCAL enable_indexscan = off"))
                    conn.execute(text("SET LOCAL enable_bitmapscan = off"))
                started = perf_counter()
                results[mode] = retrieve(conn, build, encoded, args.limit, language(test.get("language")))
                durations[mode] = (perf_counter() - started) * 1000
        reference = {row["passage_id"] for row in results["exact"]}
        returned = {row["passage_id"] for row in results["planner"]}
        expected = set(test["expected_work_ids"])
        reports.append({
            "language": test.get("language"),
            "top_k_overlap": len(reference & returned) / len(reference) if reference else None,
            "exact_hit": bool(expected.intersection(row["work_id"] for row in results["exact"])),
            "planner_hit": bool(expected.intersection(row["work_id"] for row in results["planner"])),
            "exact_ms": round(durations["exact"], 2), "planner_ms": round(durations["planner"], 2),
        })
    if not reports:
        raise ValueError("Evaluation file is empty")
    return {
        "model": BGE_MODEL, "build": build.id, "k": args.limit, "cases": reports,
        "exact_hit_rate": sum(row["exact_hit"] for row in reports) / len(reports),
        "planner_hit_rate": sum(row["planner_hit"] for row in reports) / len(reports),
        "median_exact_ms": median(row["exact_ms"] for row in reports),
        "median_planner_ms": median(row["planner_ms"] for row in reports),
    }


def extract_research_features(engine, args):
    from .recommender.features import BGETextEncoder, FeatureExtractor, MultilingualClassifier
    from .recommender.linguistic import FastTextLanguage, LIWCDictionary
    from .recommender.repository import read_evidence
    from .themes import ThemeClassifier

    requested = set(args.signals)
    backend = ThemeClassifier()
    dictionaries = {
        language: LIWCDictionary(path)
        for language, path in (("en", args.liwc_en), ("ro", args.liwc_ro))
        if path and "liwc" in requested
    }
    detector = FastTextLanguage(args.language_model) if args.language_model else None
    extractor = FeatureExtractor(
        semantic=BGETextEncoder() if "semantic" in requested else None,
        themes=MultilingualClassifier(backend) if "themes" in requested else None,
        sentiment=MultilingualClassifier(backend, sentiment=True) if "sentiment" in requested else None,
        dictionaries=dictionaries, detect=detector,
    )
    profiles = {}
    for work_id in dict.fromkeys(args.work_ids):
        with engine.connect() as conn:
            evidence = read_evidence(conn, work_id, before=args.before, review_limit=args.review_limit)
        profiles[work_id] = {key: asdict(value) for key, value in extractor.extract(evidence).items()}
    return {
        "before": args.before.isoformat() if args.before else None,
        "descriptions_treated_as_static": True,
        "language_detector": detector.version if detector else None,
        "works": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("import")
    source.add_argument("source", choices=IMPORT_SOURCES)
    source.add_argument("version")
    source.add_argument("artifact")
    source.add_argument("--source-url", required=True)
    source.add_argument("--terms-url", required=True)
    source.add_argument("--research-use", choices=REVIEW_USES)
    commands.add_parser("audit").add_argument("--summary", action="store_true")
    commands.add_parser("lightgcn-graph", help="Inspect the graph built from mapped, dated Goodreads interactions")
    features = commands.add_parser("lightgcn-features", help="Extract historical Goodreads work features")
    features.add_argument("work_ids", nargs="+", type=int)
    features.add_argument("--before", type=datetime.fromisoformat)
    features.add_argument("--review-limit", type=int, default=20)
    features.add_argument("--signals", nargs="+", choices=("semantic", "themes", "sentiment", "liwc"),
                          default=("semantic", "themes", "sentiment", "liwc"))
    features.add_argument("--language-model", type=Path)
    features.add_argument("--liwc-en", type=Path)
    features.add_argument("--liwc-ro", type=Path)
    commands.add_parser("embed")
    commands.add_parser("infer-themes")
    commands.add_parser("index")
    commands.add_parser("backfill")
    commands.add_parser("annotate").add_argument("file")
    commands.add_parser("import-links", help="Save verified source URLs from JSONL").add_argument("artifact")
    commands.add_parser("seed-gutenberg-links", help="Save URLs for the Gutenberg catalog already in the database")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("cases")
    evaluation.add_argument("--limit", type=int, choices=range(1, MAX_PAGE_SIZE + 1), default=10)
    args = parser.parse_args()
    engine = create_database_engine()
    try:
        if args.command == "audit":
            with engine.connect() as conn:
                result = collect_audit(conn)
            if args.summary:
                print(audit_summary(result))
                return
        elif args.command == "lightgcn-graph":
            from .recommender.repository import load_graph

            with engine.connect() as conn:
                graph = load_graph(conn)
            result = {
                "readers": len(graph.readers),
                "catalog_works": len(graph.works),
                "works_with_positive_edges": graph.edges[:, 1].unique().numel(),
                "positive_reader_work_pairs": len(graph.edges),
            }
        elif args.command == "lightgcn-features":
            result = extract_research_features(engine, args)
        elif args.command == "index":
            result = create_index(engine, BGE_MODEL)
        elif args.command == "evaluate":
            result = evaluate(engine, args)
        elif args.command == "backfill":
            result = {"books_matched": backfill(engine)}
        elif args.command == "annotate":
            result = {"books_annotated": apply_annotations(engine, args.file)}
        elif args.command == "import-links":
            result = {"links_added": import_book_links(engine, artifact_path(args.artifact))}
        elif args.command == "seed-gutenberg-links":
            result = {"links_added": seed_gutenberg_links(engine)}
        else:
            with engine.begin() as conn:
                if args.command == "import":
                    job = import_release(conn, args)
                elif args.command == "infer-themes":
                    job = enqueue_themes(conn)
                else:
                    job = enqueue_build(conn, BGE_MODEL)
            if job.status != "succeeded":
                process_one(engine, BGEEmbedder(), kinds=(job.kind,), job_id=job.id)
            with engine.connect() as conn:
                status = conn.execute(select(jobs).where(jobs.c.id == job.id)).mappings().one()
            if status.status != "succeeded":
                raise ValueError(f"Job {job.id} is {status.status}: {status.error or 'retry later'}")
            result = {"id": job.id, "status": status.status, "counts": status.counts}
        print(json.dumps(result, ensure_ascii=False))
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
