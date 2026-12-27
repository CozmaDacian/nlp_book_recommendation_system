"""Backfill catalog metadata from pinned local releases and apply manual labels."""

from collections import defaultdict
from itertools import batched
from pathlib import Path
import csv
import re
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring
from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert

from .constants import (
    BOOK_LABEL_FIELDS, GOODREADS_GENRES, SOURCE_BATCH_SIZE, TEI_NAMESPACE as TEI, XML_ID,
)
from .database.models import Edition, EditionSourceIdentifier
from .database.platform import book_details, releases
from .ingest import artifact_path
from .collection.sources import clean, input_lines, json_records

def year_value(value):
    match = re.fullmatch(r"(\d{4})(?:-\d{2}-\d{2})?", clean(value))
    return int(match[1]) if match else None


def author_name(value):
    name = clean(value)
    if not name:
        return None
    lifespan = re.search(r"\s*\(?(\d{4})\s*[-–]\s*(\d{4})\)?$", name)
    if lifespan:
        return {"name": name[:lifespan.start()].rstrip(" ,"), "birth_year": int(lifespan[1]),
                "death_year": int(lifespan[2])}
    return {"name": name}


def eltec_details(path):
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if Path(name).suffix == ".xml"
                   and {"level0", "level1"}.intersection(Path(name).parts)]
        seen = set()
        for member in sorted(members, key=lambda name: ("level1" not in name, name)):
            root = fromstring(archive.read(member))
            key = root.get(XML_ID) or Path(member).stem
            if key in seen:
                continue
            seen.add(key)
            authors = [
                author for tag in root.findall(".//t:titleStmt/t:author", TEI)
                if (author := author_name("".join(tag.itertext())))
            ]
            dates = root.findall(".//t:sourceDesc/t:bibl[@type='firstEdition']/t:date", TEI)
            years = [year for date in dates
                     if (year := year_value(date.get("when") or "".join(date.itertext())))]
            labels = defaultdict(list)
            for group in root.findall(".//t:textClass/t:keywords", TEI):
                group_type = clean(group.get("scheme") or group.get("type")).lower()
                for term in group.findall("t:term", TEI):
                    label = clean("".join(term.itertext()))
                    term_type = clean(term.get("type")).lower() or group_type
                    if not label:
                        continue
                    if "genre" in term_type or label.lower().endswith((" novel", " fiction", " romance")):
                        labels["genres"].append(label)
                    elif "theme" in term_type:
                        labels["themes"].append(label)
                    elif "style" in term_type:
                        labels["style"].append(label)
            yield key, authors, min(years, default=None), "first_publication", dict(labels)


def gutenberg_details(path):
    for row in csv.DictReader(input_lines(path)):
        if clean(row.get("Type")).lower() != "text":
            continue
        authors = [author for raw in (row.get("Authors") or "").split(";") if (author := author_name(raw))]
        subjects = [clean(raw) for raw in (row.get("Subjects") or "").split(";")]
        labels = defaultdict(list)
        for subject in subjects:
            if not subject or subject == "Fiction":
                continue
            if subject.lower().endswith((" fiction", " poetry", " novels", " stories")) and " -- " not in subject:
                labels["genres"].append(subject)
            elif " -- " not in subject or subject.lower().endswith(" -- fiction"):
                labels["themes"].append(subject.removesuffix(" -- Fiction"))
        yield clean(row.get("Text#")), authors, None, None, dict(labels)


def goodreads_details(path):
    for row in json_records(path):
        if not isinstance(row, dict):
            continue
        genres = sorted({
            GOODREADS_GENRES[shelf["name"]] for shelf in row.get("popular_shelves") or []
            if isinstance(shelf, dict) and shelf.get("name") in GOODREADS_GENRES
        })
        yield clean(row.get("book_id")), [], year_value(row.get("publication_year")), "edition", {"genres": genres}


def backfill(engine):
    """Match the original provider edition IDs and leave all book and review IDs intact."""
    loaded = set()
    with engine.begin() as conn:
        for provider, adapter, read in (
            ("goodreads", "goodreads-catalog", goodreads_details),
            ("gutenberg", "gutenberg-catalog", gutenberg_details),
            ("eltec-rom", "eltec-rom", eltec_details),
            ("eltec-eng", "eltec-eng", eltec_details),
        ):
            matches = dict(conn.execute(select(
                EditionSourceIdentifier.external_id, Edition.work_id,
            ).join(Edition, Edition.id == EditionSourceIdentifier.edition_id).where(
                EditionSourceIdentifier.source == provider,
            )).tuples().all())
            files = list(conn.execute(select(releases.c.artifact).where(
                releases.c.provider == adapter,
            ).order_by(releases.c.id)).scalars())
            grouped = {}
            for path in dict.fromkeys(files):
                for key, authors, year, year_kind, labels in read(artifact_path(path)):
                    work_id = matches.get(key)
                    if work_id is None or not (authors or year or any(labels.values())):
                        continue
                    row = grouped.setdefault(work_id, {
                        "work_id": work_id, "authors": [], "year": None, "year_kind": None,
                        "source": provider, "annotations": {provider: {}},
                    })
                    if authors and not row["authors"]:
                        row["authors"] = authors
                    if year and (row["year"] is None or year < row["year"]):
                        row.update(year=year, year_kind=year_kind)
                    for kind, values in labels.items():
                        existing = row["annotations"][provider].get(kind, [])
                        row["annotations"][provider][kind] = sorted(set(existing + values))
            for batch in batched(grouped.values(), SOURCE_BATCH_SIZE):
                stmt = insert(book_details).values(list(batch))
                new = stmt.excluded
                conn.execute(stmt.on_conflict_do_update(
                    index_elements=[book_details.c.work_id],
                    set_={
                        "authors": case((func.jsonb_array_length(new.authors) > 0, new.authors),
                                        else_=book_details.c.authors),
                        "year": case((book_details.c.year_kind == "first_publication",
                                      book_details.c.year), else_=func.coalesce(new.year, book_details.c.year)),
                        "year_kind": case((book_details.c.year_kind == "first_publication",
                                           book_details.c.year_kind), else_=func.coalesce(
                                               new.year_kind, book_details.c.year_kind)),
                        "annotations": book_details.c.annotations.op("||")(new.annotations),
                    },
                ))
            loaded.update(grouped)
    return len(loaded)


def apply_annotations(engine, path):
    """CSV columns are book_id, genres, themes, style. Separate labels with |."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream, engine.begin() as conn:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or set(reader.fieldnames) != {"book_id", *BOOK_LABEL_FIELDS}:
            raise ValueError("Annotation columns must be book_id, genres, themes, style")
        count = 0
        for row in reader:
            work_id = int(row["book_id"])
            labels = {field: sorted({label.strip() for label in row[field].split("|") if label.strip()})
                      for field in BOOK_LABEL_FIELDS}
            stmt = insert(book_details).values(work_id=work_id, manual_annotations=labels)
            conn.execute(stmt.on_conflict_do_update(
                index_elements=[book_details.c.work_id], set_={"manual_annotations": labels},
            ))
            count += 1
    return count
