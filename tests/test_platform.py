
from datetime import timedelta
from hashlib import sha256
import json
from zipfile import ZipFile

from alembic import command
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select, update

from book_recommender import api
from book_recommender.audit import collect_audit
from book_recommender.book_links import import_book_links, seed_gutenberg_links
from book_recommender.cli import create_index
from book_recommender.constants import BGE_DIMENSIONS, BGE_MODEL, STYLE_DIMENSIONS
from book_recommender.database.platform import active_builds, jobs, passages
from book_recommender.embeddings import enqueue_build
from book_recommender.ingest import register
from book_recommender.jobs import LostClaim, claim, enqueue, lock_claim, now
from book_recommender.metadata import apply_annotations, backfill
from book_recommender.themes import enqueue_themes
from book_recommender.worker import process_one


class FixtureEmbedder:
    def encode(self, model, revision, texts, *, query):
        assert model == BGE_MODEL
        return [[1.0, *([0.0] * (BGE_DIMENSIONS - 1))] for _ in texts]


def test_worker_claim_is_fenced(catalog_engine, alembic_config):
    command.upgrade(alembic_config, "head")
    with catalog_engine.begin() as conn:
        job = enqueue(conn, "fixture", {}, "test-lost-claim")
    first = claim(catalog_engine, ("fixture",))
    assert claim(catalog_engine, ("fixture",)) is None
    with catalog_engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.id == job.id).values(
            lease_until=now() - timedelta(seconds=1)
        ))
    second = claim(catalog_engine, ("fixture",))
    assert second.id == first.id and second.lease_token != first.lease_token
    with catalog_engine.begin() as conn, pytest.raises(LostClaim):
        lock_claim(conn, first)


def test_imports_rest_and_bilingual_vector_builds(catalog_engine, alembic_config, tmp_path, monkeypatch):
    command.upgrade(alembic_config, "head")
    fake = FixtureEmbedder()
    monkeypatch.setattr(api, "embedder", fake)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    def write_jsonl(name, *records):
        path = tmp_path / name
        path.write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
        return path

    def write_eltec(code, title, content):
        path = tmp_path / f"{code}.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr(f"release/level1/{code}.xml", f"""
                <TEI xmlns="http://www.tei-c.org/ns/1.0" xml:id="{code}" xml:lang="{code}">
                  <teiHeader><fileDesc><titleStmt><title>{title}</title><author>A. Writer</author></titleStmt>
                    <sourceDesc><bibl type="firstEdition"><date>1885</date></bibl></sourceDesc>
                  </fileDesc></teiHeader>
                  <text><body><p>{content}</p></body></text>
                </TEI>
            """.strip())
        return path

    def run_source(source, path, *, use=None):
        data = {
            "source": source, "version": "fixture-v1", "artifact": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "source_url": "https://example.org/data", "terms_url": "https://example.org/terms",
            "review_use": use,
        }
        with catalog_engine.begin() as conn:
            job = register(conn, data)
        assert process_one(catalog_engine, fake, job_id=job.id)
        with catalog_engine.begin() as conn:
            rerun = register(conn, data)
        assert rerun.id == job.id and rerun.status == "succeeded"

    with TestClient(api.app, base_url="http://127.0.0.1:8080") as client:
        assert client.get("/v1/books").status_code == 200
        assert client.get("/v1/books", headers={"Host": "example.org"}).status_code == 400
        source = write_jsonl("goodreads.jsonl", {
            "book_id": "g1", "title": "The Same Book", "isbn13": "9780000000002",
            "publication_year": "1920", "popular_shelves": [{"name": "mystery"}],
        })
        run_source("goodreads-catalog", source, use="academic")
        source = write_jsonl("amazon.jsonl", {
            "parent_asin": "a1", "title": "The Same Book", "details": {"ISBN-13": "9780000000002"}
        })
        run_source("amazon-books-catalog", source, use="authorized")
        run_source("goodreads-reviews", write_jsonl(
            "goodreads-reviews.jsonl",
            {"review_id": "r1", "book_id": "g1", "review_text": "O carte foarte frumoasă.", "language": "ron"},
            {"review_id": "r2", "book_id": "missing", "review_text": "Unlinked"},
        ), use="academic")
        run_source("amazon-books-reviews", write_jsonl(
            "amazon-reviews.jsonl", {"parent_asin": "a1", "text": "A great book.", "language": "eng", "rating": 4}
        ), use="authorized")
        unlinked = client.get("/v1/reviews", params={"linked": False}).json()["items"]
        assert [item["text"] for item in unlinked] == ["Unlinked"]
        works = client.get("/v1/books", params={"q": "same book"}).json()["items"]
        work = next(item for item in works if item["title"] == "The Same Book")
        links = write_jsonl(
            "book-links.jsonl",
            {"book_id": work["id"], "source": "wikipedia", "kind": "reference", "language": "en",
             "url": "https://en.wikipedia.org/w/index.php?oldid=123", "revision": "123"},
            {"book_id": work["id"], "source": "wikisource", "kind": "text", "scope": "chapter", "language": "ro",
             "url": "https://ro.wikisource.org/w/index.php?oldid=456", "revision": "456"},
        )
        assert import_book_links(catalog_engine, links) == 2
        assert import_book_links(catalog_engine, links) == 0
        base_links = f"/v1/books/{work['id']}/links"
        assert len(client.get(base_links).json()["items"]) == 2
        assert client.get(base_links, params={"kind": "text", "lang": "ro"}).json()["items"][0]["scope"] == "chapter"
        assert client.get(base_links, params={"kind": "reference"}).json()["items"][0]["revision"] == "123"
        assert client.get("/v1/books/999999999/links").status_code == 404
        route = f"/v1/reviews?book_id={work['id']}"
        first_page = client.get(f"{route}&limit=1").json()
        next_page = client.get(f"{route}&after={first_page['next_cursor']}").json()
        assert {item["source"] for item in first_page["items"] + next_page["items"]} == {
            "goodreads", "amazon-books",
        }
        assert [x["text"] for x in client.get(f"{route}&lang=ro").json()["items"]] == [
            "O carte foarte frumoasă."
        ]
        for code, suffix, title in (("ro", "rom", "Grădina"), ("en", "eng", "The Garden")):
            run_source(f"eltec-{suffix}", write_eltec(code, title, title + " is the text."))
        assert backfill(catalog_engine) == 3
        assert backfill(catalog_engine) == 3
        genres = client.get("/v1/books", params={"genre": "Mystery"}).json()["items"]
        assert [(item["title"], item["year_kind"]) for item in genres] == [("The Same Book", "edition")]
        novel = client.get("/v1/books", params={"author": "A. Writer", "year": 1885, "lang": "ro"}).json()["items"][0]
        assert novel["year_kind"] == "first_publication"
        manual = tmp_path / "labels.csv"
        manual.write_text(
            f"book_id,genres,themes,style\n{novel['id']},mystery|Crime/Drama,Nature,Lyrical\n",
            encoding="utf-8",
        )
        assert apply_annotations(catalog_engine, manual) == 1
        assert apply_annotations(catalog_engine, manual) == 1
        assert client.get("/v1/books?theme=Nature").json()["items"][0]["style"] == ["Lyrical"]
        catalog = client.get("/v1/labels")
        assert catalog.status_code == 200
        assert catalog.json() == {"genres": ["Crime/Drama", "Mystery"], "themes": ["Nature"]}
        route = "/v1/genres/mYsTeRy/books"
        genre_page = client.get(route, params={"limit": 1}).json()
        assert [row["id"] for row in genre_page["items"]] == [work["id"]]
        genre_next = client.get(route, params={"after": genre_page["next_cursor"]}).json()
        assert [row["id"] for row in genre_next["items"]] == [novel["id"]]
        assert genre_next["next_cursor"] is None
        slash_genre = client.get("/v1/genres/Crime%2FDrama/books").json()
        assert [row["id"] for row in slash_genre["items"]] == [novel["id"]]
        assert client.get("/v1/genres/unknown/books").json() == {"items": [], "next_cursor": None}
        assert client.get(f"/v1/books/{novel['id']}/text").json()["text"] == "Grădina is the text."
        assert client.get(f"/v1/books/{work['id']}/text").status_code == 404
        with catalog_engine.begin() as conn:
            queued_build = enqueue_build(conn, BGE_MODEL)
        assert process_one(catalog_engine, fake, batch_size=1, job_id=queued_build.id)
        assert create_index(catalog_engine, BGE_MODEL)["bytes"] > 0
        for query, lang in (("garden", "ro"), ("grădină", "en")):
            hits = client.get("/v1/books", params={"mode": "semantic", "q": query, "lang": lang})
            assert hits.status_code == 200, hits.text
            assert {tuple(row["languages"]) for row in hits.json()["items"]} == {(lang,)}
        class FixtureThemeClassifier:
            def scores(self, texts, language, labels):
                return [{"labels": labels, "scores": [
                    0.9 if label in {"family relationships", "relațiile de familie"} else 0.1
                    for label in labels
                ]} for _ in texts]

        with catalog_engine.begin() as conn:
            theme_job = enqueue_themes(conn)
        assert process_one(catalog_engine, fake, job_id=theme_job.id,
                           theme_classifier=FixtureThemeClassifier())
        with catalog_engine.begin() as conn:
            assert enqueue_themes(conn).status == "succeeded"
        theme_url = f"/v1/books/{novel['id']}/themes"
        theme_result = client.get(theme_url, params={"lang": "ro", "include_vectors": True})
        assert theme_result.status_code == 200, theme_result.text
        theme_profile, = theme_result.json()["profiles"]
        assert theme_profile["themes"][0]["id"] == "family"
        assert len(theme_profile["theme_vector"]) == BGE_DIMENSIONS
        assert "theme_vector" not in client.get(theme_url).json()["profiles"][0]
        assert client.get(theme_url, params={"lang": "en"}).json()["profiles"] == []
        english = client.get("/v1/books", params={"lang": "en"}).json()["items"]
        matching = client.get(f"/v1/books/{novel['id']}/similar", params={"lang": "en"})
        assert matching.status_code == 200, matching.text
        matches = matching.json()["items"]
        assert matches
        assert {book["id"] for book in matches} <= {book["id"] for book in english}
        assert all({"kind": "similar_book_passages"} in book["reasons"] for book in matches)
        excluded = client.post("/v1/recommendations", json={
            "liked_ids": [novel["id"]], "excluded_ids": [book["id"] for book in matches], "lang": "en",
        })
        assert excluded.status_code == 200 and excluded.json()["items"] == []
        catalog = tmp_path / "gutenberg.csv"
        catalog.write_text("Text#,Type,Issued,Title,Language\n123,Text,2000-01-01,Fixture Ebook,en\n",
                           encoding="utf-8")
        run_source("gutenberg-catalog", catalog)
        assert seed_gutenberg_links(catalog_engine) == 1
        assert seed_gutenberg_links(catalog_engine) == 0
        ebook = client.get("/v1/books", params={"q": "Fixture Ebook"}).json()["items"][0]
        ebook_links = client.get(f"/v1/books/{ebook['id']}/links").json()["items"]
        assert [(link["url"], link["scope"]) for link in ebook_links] == [
            ("https://www.gutenberg.org/ebooks/123", "book"),
        ]
    with catalog_engine.connect() as conn:
        assert len(conn.execute(select(active_builds)).all()) == 1
        assert len(conn.execute(select(passages)).all()) == 2
        report = collect_audit(conn)
        assert report['migration'] == '0008'
        assert report['totals']['active_passage_embeddings'] == 2
        assert sum(row['works'] for row in report['coverage'] if row['lang'] == 'ro') >= 1


def test_bulk_catalog_updates_preserve_ids(catalog_engine, alembic_config):
    from book_recommender.database.models import Edition, Work
    from book_recommender.ingest import bulk_catalog
    from book_recommender.collection.sources import CatalogRecord

    command.upgrade(alembic_config, "head")
    with catalog_engine.begin() as conn:
        work = CatalogRecord("test-work", "Bulk title")
        assert bulk_catalog(conn, (work,), provider="openlibrary", editions=False) == {}
        work_id = conn.execute(select(Work.id).where(Work.title == work.title)).scalar_one()
        assert bulk_catalog(
            conn, (CatalogRecord("test-work", "Corrected title"),),
            provider="openlibrary", editions=False,
        ) == {}
        editions = (
            CatalogRecord("edition-ro", "Titlu", "test-work", "ro", is_edition=True),
            CatalogRecord("edition-en", "Title", "test-work", "en", is_edition=True),
            CatalogRecord("unmatched", "Missing", "unknown", "en", is_edition=True),
        )
        assert bulk_catalog(conn, editions, provider="openlibrary", editions=True) == {
            2: "Missing or ambiguous source work link"
        }
        assert conn.execute(select(Work.title).where(Work.id == work_id)).scalar_one() == "Corrected title"
        assert set(conn.execute(select(Edition.language_code).where(Edition.work_id == work_id)).scalars()) == {"ro", "en"}
