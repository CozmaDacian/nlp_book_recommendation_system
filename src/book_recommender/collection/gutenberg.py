"""Collect bounded writing samples from approved Gutenberg editions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError
from urllib.request import urlopen


MIRROR = "https://mirror.eu.ossplanet.net/gutenberg/"
MAX_DOWNLOAD = 8 * 1024 * 1024
SAMPLE_WORDS = 300
SAMPLE_COUNT = 3
GUTENBERG_MARKER = r"^\*{{3}} ?{} OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$"


def sample_body(text):
    start = re.search(GUTENBERG_MARKER.format("START"), text, re.I | re.M)
    end = re.search(GUTENBERG_MARKER.format("END"), text, re.I | re.M)
    if not start or not end or start.end() >= end.start():
        raise ValueError("Missing Gutenberg text boundaries")
    words = list(re.finditer(r"\S+", text[start.end():end.start()]))
    body = text[start.end():end.start()]
    if len(words) < SAMPLE_WORDS * SAMPLE_COUNT:
        raise ValueError("Book is too short for three independent samples")
    excerpts = []
    section_size = len(words) // SAMPLE_COUNT
    for index in range(SAMPLE_COUNT):
        offset = index * section_size + (section_size - SAMPLE_WORDS) // 2
        excerpts.append(body[words[offset].start():words[offset + SAMPLE_WORDS - 1].end()])
    return "\n\n[…]\n\n".join(excerpts)


def collect(row):
    ebook = str(row["ebook_id"])
    if not re.fullmatch(r"[1-9]\d{0,8}", ebook):
        raise ValueError("Invalid Gutenberg ebook ID")
    if row["language"] not in {"en", "ro"} or not row["title"].strip():
        raise ValueError("Book requires a title and an English or Romanian text edition")
    work_id = row["work_id"]
    if type(work_id) is not int or work_id < 1:
        raise ValueError("Invalid destination work ID")
    if row.get("approved") is not True:
        raise ValueError("The edition must be approved for storing excerpts")
    url = f"https://www.gutenberg.org/ebooks/{ebook}"
    path = "/".join([*ebook[:-1], ebook]) if len(ebook) > 1 else f"0/{ebook}"
    for filename in (f"{ebook}-0.txt", f"{ebook}.txt"):
        try:
            with urlopen(f"{MIRROR}{path}/{filename}", timeout=15) as response:
                raw = response.read(MAX_DOWNLOAD + 1)
        except (URLError, TimeoutError):
            continue
        if len(raw) > MAX_DOWNLOAD:
            continue
        try:
            sample = sample_body(raw.decode("utf-8-sig"))
        except ValueError:
            continue
        return dict(id=ebook, work_id=work_id, title=row["title"], language=row["language"],
                    text=sample, source_url=url, is_excerpt=True)
    raise ValueError("No suitable UTF-8 text file was available")


def collect_or_report(row):
    try:
        return collect(row), None
    except ValueError as error:
        return None, {"ebook_id": row.get("ebook_id"), "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON array of approved ebook editions")
    parser.add_argument("output", type=Path, help="New JSONL file for the catalog importer")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        parser.error("Manifest must be an array of objects")
    if len({(row.get("work_id"), row.get("language")) for row in rows}) != len(rows):
        parser.error("Choose one edition per catalog work and language")
    failures = []
    saved = 0
    with args.output.open("x", encoding="utf-8") as output, ThreadPoolExecutor(max_workers=2) as pool:
        for record, failure in pool.map(collect_or_report, rows):
            if failure:
                failures.append(failure)
            else:
                print(json.dumps(record, ensure_ascii=False), file=output)
                saved += 1
    print(json.dumps({"collected": saved, "failures": failures}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
