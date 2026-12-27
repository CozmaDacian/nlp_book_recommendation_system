import csv
import json

import pytest

from book_recommender.collection.kaggle_rom import prepare


def test_kaggle_prepares_only_approved_works_and_keeps_target_id(tmp_path):
    source = tmp_path / "corpus.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Titlu", "Continut", "Autor"])
        writer.writerow(["Titlu românesc", "Opening. End. Navigation.", "de Autor"])
        writer.writerow(["Unapproved", "Unapproved content.", "Other Author"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "page": "Titlu românesc", "title": "Titlu românesc", "author": "de Autor",
        "book_id": 42, "end_at": "End.",
    }]), encoding="utf-8")
    destination = tmp_path / "text.jsonl"
    assert prepare(source, manifest, destination) == 1
    result = json.loads(destination.read_text(encoding="utf-8"))
    assert result["work_id"] == 42
    assert result["text"] == "Opening. End."
    assert result["source_url"].startswith("https://ro.wikisource.org/")
    with pytest.raises(FileExistsError):
        prepare(source, manifest, destination)
