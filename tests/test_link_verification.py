import pytest

from book_recommender.book_links import link_record


def test_link_verification_is_preserved():
    record = {"book_id": 1, "source": "gutenberg", "kind": "text", "scope": "book",
              "url": "https://www.gutenberg.org/ebooks/174",
              "verification": {"rights": "public_domain_us_claim"}}
    assert link_record(record)["verification"] == record["verification"]
    assert link_record({k: v for k, v in record.items() if k != "verification"})["verification"] is None


def test_link_verification_requires_an_object():
    with pytest.raises(ValueError, match="verification"):
        link_record({"book_id": 1, "source": "wikisource", "kind": "reference",
                     "url": "https://en.wikisource.org/?curid=1", "verification": "unknown"})
