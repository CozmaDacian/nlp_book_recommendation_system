"""Index ROST records and import matching Wikisource archive texts."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import file_digest
import io
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from zipfile import ZipFile

from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import insert as upsert

from book_recommender.book_links import link_record
from book_recommender.database.database import create_database_engine
from book_recommender.database.models import Edition, WorkSourceIdentifier
from book_recommender.database.platform import book_details, book_links, documents, releases
from book_recommender.ingest import edition, lookup, owning_work, save_record
from book_recommender.collection.sources import SOURCES, TextRecord

ROST_URL = "https://www.kaggle.com/datasets/sandamariaavram/rost-romanian-stories-and-other-texts"
WIKI_TERMS = "https://ro.wikisource.org/wiki/Wikisource:Drepturi_de_autor"
HISTORICAL_AUTHORS = (
    "Barbu Ștefănescu Delavrancea", "Emil Gârleanu", "Ioan Slavici", "Ion Creangă",
    "Liviu Rebreanu", "Mihai Eminescu", "Nicolae Filimon", "Petre Ispirescu",
)


def normalized(value):
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )))


def wiki_key(url):
    parsed = urlsplit(url)
    if parsed.hostname == "ro.wikisource.org" and parsed.path.startswith("/wiki/"):
        return normalized(unquote(parsed.path.removeprefix("/wiki/")))
    return None


def load_wikisource(path):
    result = defaultdict(list)
    csv.field_size_limit(4 * 1024 * 1024)
    with ZipFile(path) as archive, archive.open("CorpusRomanaWikisource900.csv") as data:
        for row in csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig")):
            author = normalized(row["Autor"].strip().removeprefix("de "))
            result[(normalized(row["Titlu"]), author)].append((row["Titlu"].strip(), row["Continut"].strip()))
    return result


def release(conn, provider, version, artifact, source_url, terms_url):
    with artifact.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    conn.execute(upsert(releases).values(
        provider=provider, version=version, artifact=str(artifact), sha256=checksum,
        source_url=source_url, terms_url=terms_url, review_use="authorized",
    ).on_conflict_do_nothing(index_elements=[releases.c.provider, releases.c.version]))
    return conn.execute(select(releases.c.id).where(
        releases.c.provider == provider, releases.c.version == version,
        releases.c.sha256 == checksum,
    )).scalar_one()


def rost_identifier(row):
    return row["Code"].strip() + ":" + row["File Name"].strip()


def add_rost(conn, rows, archive, release_id):
    counts = Counter()
    historical = {normalized(name) for name in HISTORICAL_AUTHORS}
    linked_works = defaultdict(set)
    for work_id, url in conn.execute(select(book_links.c.work_id, book_links.c.url)):
        if key := wiki_key(url):
            linked_works[key].add(work_id)
    with_text = set(conn.execute(select(Edition.work_id).join(
        documents, documents.c.edition_id == Edition.id
    ).where(documents.c.language_code == "ro")).scalars())
    for row in rows:
        author, separator, title = row["Author - Title"].strip().partition(" - ")
        if not separator or not title.strip():
            raise ValueError(f"Invalid ROST metadata for {row['Code']}")
        author, title = author.strip(), title.strip()
        source = urlsplit(row["URL"].strip())
        url = urlunsplit(source._replace(scheme="https"))
        key = wiki_key(url)
        identifier = rost_identifier(row)
        work_id = lookup(conn, WorkSourceIdentifier, "rost", identifier)
        if work_id is None:
            candidates = linked_works.get(key, set())
            if len(candidates) == 1:
                work_id = next(iter(candidates))
            else:
                work_id = owning_work(conn, edition(conn, "rost", identifier, title, "ro", None))
            conn.execute(insert(WorkSourceIdentifier).values(
                source="rost", external_id=identifier, work_id=work_id
            ))
        details = dict(source="rost", authors=[author])
        if row["Year"].strip().isdigit():
            details.update(year=int(row["Year"]), year_kind="publication")
        conn.execute(upsert(book_details).values(work_id=work_id, **details)
                     .on_conflict_do_nothing(index_elements=[book_details.c.work_id]))
        link = link_record(dict(book_id=work_id, source="rost", kind="text", scope="book", language="ro", url=url))
        conn.execute(upsert(book_links).values(**link)
                     .on_conflict_do_nothing(index_elements=[book_links.c.work_id, book_links.c.url]))
        counts["indexed"] += 1
        author_key = normalized(author)
        bodies = archive.get((key, author_key)) or archive.get((normalized(title), author_key), ())
        if work_id in with_text:
            counts["already_has_text"] += 1
        elif author_key in historical and len(bodies) == 1 and bodies[0][1]:
            wiki_title, body = bodies[0]
            text_url = "https://ro.wikisource.org/wiki/" + quote(wiki_title.replace(" ", "_"), safe="/")
            record = TextRecord("rost:" + identifier, title, "ro", body, target_work_id=work_id, source_url=text_url)
            rejected = save_record(conn, SOURCES["wikisource-text"], release_id, record)
            if rejected:
                raise ValueError(rejected)
            counts["text_imported"] += 1
            with_text.add(work_id)
        else:
            counts["source_link_only"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    args = parser.parse_args()
    rost_file = args.data / "kaggle/rost-details.csv"
    wiki_file = args.data / "kaggle/romanian-wikisource-literature-corpus.zip"
    with rost_file.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({rost_identifier(row) for row in rows}) != len(rows):
        raise ValueError("ROST code and filename pairs must be unique")
    archive = load_wikisource(wiki_file)
    engine = create_database_engine()
    with engine.begin() as conn:
        wiki_release = release(conn, "wikisource-text", "rost-wikisource-kaggle-v1", wiki_file, ROST_URL, WIKI_TERMS)
        counts = add_rost(conn, rows, archive, wiki_release)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
