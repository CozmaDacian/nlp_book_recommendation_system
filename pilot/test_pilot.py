import gzip
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from judge import assemble_fixture_chapters, checked_labels, identity_check
from pilot_sources import GUTENBERG_PREFIX, digest, get_bytes, gutenberg_fragment, wikisource_fragment, wikisource_genre
from wikipedia_mcp import handle
from run_pilot import model_message
from judge import PROPOSALS


def evidence(kind, text, url=""):
    return {"kind": kind, "text": text, "sha256": digest(text), "url": url}


def claim(kind, *quotes):
    return {"labels": [{"label": "Exile", "kind": kind,
                        "citations": [{"evidence_id": key, "quote": quote} for key, quote in quotes]}]}


GRADE = {"judgments": [{"index": 0, "score": 3, "reason": "The wording supports the proposed label."}]}


class PilotTests(unittest.TestCase):
    def test_chapter_assembly_classifies_complete_fragment_and_unavailable(self):
        chapters = [("1", "First test chapter"), ("2", "Second test chapter")]
        self.assertEqual(assemble_fixture_chapters(["1", "2"], chapters),
                         ("complete", "First test chapter\n\nSecond test chapter"))
        self.assertEqual(assemble_fixture_chapters(["1", "2"], chapters[:1])[0], "fragment")
        self.assertEqual(assemble_fixture_chapters(["1", "2"], chapters[::-1])[0], "fragment")
        self.assertEqual(assemble_fixture_chapters(["1", "2"], []), ("unavailable", ""))

    def test_identity_conflict_rejects_wrong_author_or_translation(self):
        self.assertEqual(identity_check(title=True), 1)
        self.assertEqual(identity_check(title=True, author=True, language=True), 2)
        self.assertEqual(identity_check(title=True, author=True, language=True, edition=True), 3)
        self.assertEqual(identity_check(conflict=True, title=True, edition=True), 0)

    def test_review_only_theme_is_capped_and_stays_a_suggestion_in_both_languages(self):
        for sample in ("Povestea tratează tema exilului.", "The story explores exile."):
            sources = {"r": evidence("review", sample)}
            rows = checked_labels(claim("theme", ("r", sample)), GRADE, sources, allow_review_fallback=True)
            self.assertEqual([(row["score"], row["status"]) for row in rows],
                             [(1, "review-based suggestion")])
            self.assertEqual(checked_labels(claim("genre", ("r", sample)), GRADE, sources,
                                            allow_review_fallback=True), [])
            self.assertEqual(checked_labels(claim("theme", ("r", sample)), GRADE, sources), [])

    def test_missing_evidence_and_unquoted_model_claim_are_rejected(self):
        sources = {"a": evidence("fragment", "There is a real quote in this paragraph.")}
        self.assertEqual(checked_labels(claim("theme", ("a", "This quotation is made up")), GRADE, sources), [])
        self.assertEqual(checked_labels(claim("theme", ("wrong", "a real quote")), GRADE, sources), [])
        self.assertEqual(checked_labels({"labels": []}, {"judgments": []}, {}), [])
        with self.assertRaises(ValueError):
            checked_labels({"labels": "wrong shape"}, GRADE, sources)

    def test_score_three_requires_different_sources_and_distinct_spans(self):
        sources = {
            "a": evidence("fragment", "They spent years in exile.", "https://example.org/a"),
            "b": evidence("editorial", "Exile occupies a central place.", "https://example.com/b"),
        }
        single = checked_labels(claim("theme", ("a", "spent years in exile")), GRADE, sources)
        both = checked_labels(claim("theme", ("a", "spent years in exile"), ("b", "occupies a central place")),
                              GRADE, sources)
        self.assertEqual(single[0]["score"], 2)
        self.assertEqual(both[0]["score"], 3)

    def test_wikisource_passes_a_short_extract_limit_and_pins_revision(self):
        page = {"pageid": 13, "title": "Cartea/Capitolul I", "revisions": [{"revid": 99}],
                "extract": " ".join(["Proză"] * 110)}
        with patch("pilot_sources.mediawiki", return_value={"pages": [page]}) as request:
            row = wikisource_fragment("ro", "Cartea/Capitolul I")
        self.assertEqual(request.call_args.args[1]["exchars"], 520)
        self.assertLessEqual(len(row["text"]), 520)
        self.assertEqual(row["revision"], "99")
        self.assertIn("oldid=99", row["url"])

    def test_wikisource_genre_records_the_actual_source_category(self):
        page = {"pageid": 13, "title": "Romanul", "revisions": [{"revid": 99}],
                "categories": [{"title": "Categorie:Romane"}]}
        with patch("pilot_sources.mediawiki", return_value={"pages": [page]}):
            genre = wikisource_genre("ro", "Romanul")
        self.assertEqual(genre["declared_genre"], "roman")
        self.assertEqual(genre["source_field"], "Categorie:Romane")
        self.assertIn("oldid=99", genre["url"])

    def test_gutenberg_uses_catalog_language_and_bounded_prefix(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "catalog.csv.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write("Text#,Type,Title,Language,Authors\n123,Text,Fixture,en,Fixture Writer\n")
            opening = ("This is the start of the synthetic prose passage, and it has enough words for the test. "
                       "The second sentence helps the bounded parser find a genuine paragraph in this fixture. "
                       "The third sentence completes the test paragraph.")
            raw = f"*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n\n{opening}".encode()
            url = "https://gutenberg.pglaf.org/cache/epub/123/pg123.txt"
            with patch("pilot_sources.get_bytes", return_value=(raw, url)) as fetch:
                row = gutenberg_fragment(path, 123, "en")
            self.assertEqual(fetch.call_args.kwargs["headers"]["Range"], f"bytes=0-{GUTENBERG_PREFIX - 1}")
            self.assertTrue(fetch.call_args.kwargs["prefix"])
            self.assertEqual(row["text"], opening)
            with self.assertRaises(ValueError):
                gutenberg_fragment(path, 123, "ro")

    def test_prefix_reads_no_more_than_the_limit(self):
        class FakeResponse(io.BytesIO):
            def geturl(self):
                return "https://example.org/fixture"

        with patch("pilot_sources.urlopen", return_value=FakeResponse(b"0123456789")):
            body, _ = get_bytes("https://example.org/fixture", limit=3, prefix=True)
        self.assertEqual(body, b"012")

    def test_mcp_lists_only_read_only_wikipedia_tools(self):
        tools = handle({"id": 1, "method": "tools/list"})["result"]["tools"]
        self.assertEqual({row["name"] for row in tools}, {"search_wikipedia", "read_wikipedia_article"})
        self.assertTrue(all(row["annotations"]["readOnlyHint"] for row in tools))
        denied = handle({"id": 2, "method": "tools/call", "params": {"name": "delete"}})
        self.assertTrue(denied["result"]["isError"])

    def test_structured_run_disables_reasoning_and_rejects_empty_content(self):
        response = {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
        with patch("run_pilot.local_json", return_value=response) as request:
            with self.assertRaisesRegex(ValueError, "complete structured"):
                model_message("fixture-model", [], schema=PROPOSALS)
        self.assertEqual(request.call_args.args[1]["reasoning_effort"], "none")


if __name__ == "__main__":
    unittest.main()
