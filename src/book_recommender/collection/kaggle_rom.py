"""Prepare approved works from the Romanian Wikisource Kaggle CSV or ZIP."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

CSV_NAME = "CorpusRomanaWikisource900.csv"
MAX_CSV_BYTES = 64 * 1024 * 1024
MAX_FIELD_BYTES = 4 * 1024 * 1024


@contextmanager
def catalogue(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            member = archive.getinfo(CSV_NAME)
            if member.file_size > MAX_CSV_BYTES:
                raise ValueError("Kaggle CSV exceeds the supported archive size")
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                yield stream
    else:
        if path.stat().st_size > MAX_CSV_BYTES:
            raise ValueError("Kaggle CSV exceeds the supported size")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield stream


def prepare(source, approval_path, output):
    approved = json.loads(approval_path.read_text(encoding="utf-8"))
    if not isinstance(approved, list) or not approved:
        raise ValueError("Supply a nonempty approval manifest")
    by_page = {}
    for row in approved:
        page = row["page"]
        if page in by_page:
            raise ValueError(f"Duplicate approved page: {page}")
        if not row.get("author") or not row.get("title"):
            raise ValueError("Each approved page needs a title and an author")
        by_page[page] = row
    prepared = {}
    limit = csv.field_size_limit(MAX_FIELD_BYTES)
    try:
        with catalogue(source) as stream:
            reader = csv.DictReader(stream)
            if not {"Titlu", "Continut", "Autor"}.issubset(reader.fieldnames or []):
                raise ValueError("Missing Romanian Wikisource corpus columns")
            for record in reader:
                page = (record["Titlu"] or "").strip()
                approved_row = by_page.get(page)
                if approved_row is None:
                    continue
                if page in prepared:
                    raise ValueError(f"Source contains multiple occurrences of {page}")
                if (record["Autor"] or "").strip() != approved_row["author"]:
                    raise ValueError(f"Source author does not match the approval for {page}")
                body = (record["Continut"] or "").replace("\x00", "").strip()
                if marker := approved_row.get("end_at"):
                    prose, found, _ = body.partition(marker)
                    if not found:
                        raise ValueError(f"Missing approved text boundary for {page}")
                    body = prose + marker
                if not body:
                    raise ValueError(f"Empty approved text for {page}")
                item = {
                    "id": "kaggle-ro:" + hashlib.sha256(page.encode()).hexdigest()[:24],
                    "title": approved_row["title"], "language": "ro", "text": body,
                    "source_url": "https://ro.wikisource.org/wiki/" + quote(page.replace(" ", "_"), safe="/"),
                }
                if "book_id" in approved_row:
                    book_id = approved_row["book_id"]
                    if type(book_id) is not int or book_id < 1:
                        raise ValueError(f"Invalid target book ID for {page}")
                    item["work_id"] = book_id
                prepared[page] = item
    finally:
        csv.field_size_limit(limit)
    if missing := by_page.keys() - prepared.keys():
        raise ValueError("Approved pages missing from source: " + ", ".join(sorted(missing)))
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for page in by_page:
            print(json.dumps(prepared[page], ensure_ascii=False), file=stream)
    return len(prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("approved_manifest", type=Path)
    parser.add_argument("output_jsonl", type=Path)
    args = parser.parse_args()
    try:
        count = prepare(args.archive, args.approved_manifest, args.output_jsonl)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps({"approved_texts_prepared": count}))


if __name__ == "__main__":
    main()
