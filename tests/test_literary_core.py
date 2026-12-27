import unittest

from book_recommender.literary_core import STYLE_DIMENSIONS, style, supported_labels


class LiteraryCoreTests(unittest.TestCase):
    def test_style_requires_enough_text_and_normalizes_each_language(self):
        self.assertIsNone(style(["Eu citesc."], "ro"))
        for language, text in (("ro", "Eu am citit și am scris despre sate. "),
                               ("en", "I read and wrote about villages. ")):
            features, vector = style([text * 10], language)
            self.assertEqual(len(features), STYLE_DIMENSIONS)
            self.assertAlmostEqual(sum(x * x for x in vector), 1.0)

    def test_judge_rejects_made_up_quote_and_unknown_microgenre(self):
        passages = [{"id": 42, "body": "She left the village and never returned."}]
        proposals = {"labels": [
            {"kind": "theme", "label": "exile", "quote": "left the village", "passage_id": 42},
            {"kind": "theme", "label": "loyalty", "quote": "pledged lasting loyalty", "passage_id": 42},
            {"kind": "microgenre", "label": "unknown", "quote": "left the village", "passage_id": 42},
        ]}
        scores = {"scores": [{"index": i, "score": 2} for i in range(3)]}
        self.assertEqual([x["label"] for x in supported_labels(passages, proposals, scores)], ["exile"])
