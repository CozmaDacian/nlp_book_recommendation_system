"""Match Kaggle Amazon Books reviews to catalog works that already have book text."""

import ast
from collections import defaultdict
import csv
import gzip
import io
import json
import re
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile


KAGGLE_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/mohamedbakhet/amazon-books-reviews"


def download(path):
    if path.exists():
        return path
    from shutil import copyfileobj

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with urlopen(KAGGLE_DOWNLOAD, timeout=60) as response, partial.open("xb") as stream:
        copyfileobj(response, stream, 1024 * 1024)
    with ZipFile(partial) as archive:
        if not {"books_data.csv", "Books_rating.csv"}.issubset(archive.namelist()):
            raise ValueError("Unexpected Amazon Books archive")
    partial.rename(path)
    return path


def normalize(value):
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )))


def author_key(value):
    return " ".join(sorted(normalize(value).split()))


def authors(value):
    try:
        names = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return ()
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return tuple(sorted({author_key(name) for name in names if normalize(name)}))
    return ()


def candidate_works(audit, eligible_work_ids):
    matches = defaultdict(set)
    for row in audit["matches"]:
        if row["status"] != "title_author" or row["work_id"] not in eligible_work_ids:
            continue
        names = tuple(sorted({author_key(name) for name in row["goodreads_author"].split(";") if name.strip()}))
        if names:
            matches[(normalize(row["source_title"]), names)].add(row["work_id"])
    return matches


def matching_titles(archive, candidates):
    candidate_titles = {title for title, _ in candidates}
    metadata = defaultdict(set)
    with archive.open("books_data.csv") as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            title = normalize(row.get("Title") or "")
            if title in candidate_titles:
                metadata[title].add(authors(row.get("authors") or ""))
    matched = {}
    for title, author_sets in metadata.items():
        if len(author_sets) != 1:
            continue
        names = next(iter(author_sets))
        works = candidates.get((title, names), ())
        if len(works) == 1:
            matched[title] = next(iter(works))
    return matched


def stage_reviews(path, audit, eligible_work_ids, output):
    csv.field_size_limit(8 * 1024 * 1024)
    with ZipFile(path) as archive:
        titles = matching_titles(archive, candidate_works(audit, eligible_work_ids))
        if not titles:
            return {"matched_titles": 0, "reviews": 0}
        counts = defaultdict(int)
        with archive.open("Books_rating.csv") as raw, io.TextIOWrapper(
            raw, encoding="utf-8-sig", newline=""
        ) as stream, gzip.open(output, "xt", encoding="utf-8", newline="\n") as out:
            for index, row in enumerate(csv.DictReader(stream)):
                work_id = titles.get(normalize(row.get("Title") or ""))
                body = (row.get("review/text") or "").strip()
                if work_id is None or not body:
                    continue
                try:
                    rating = float(row["review/score"])
                    timestamp = int(row["review/time"]) * 1000
                except (KeyError, ValueError, TypeError):
                    continue
                if not 1 <= rating <= 5:
                    continue
                record = dict(catalog_work_id=work_id, asin=row.get("Id"), text=body,
                              title=row.get("review/summary"), rating=rating, timestamp=timestamp,
                              kaggle_row=index)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[work_id] += 1
    return {"matched_titles": len(titles), "books_with_reviews": len(counts), "reviews": sum(counts.values())}
