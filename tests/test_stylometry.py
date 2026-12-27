import unittest

from book_recommender.stylometry import STYLE_DIMENSIONS, style


class StylometryTests(unittest.TestCase):
    def test_style_requires_enough_text_and_normalizes_each_language(self):
        self.assertIsNone(style(["Eu citesc."], "ro"))
        for language, text in (("ro", "Eu am citit și am scris despre sate. "),
                               ("en", "I read and wrote about villages. ")):
            features, vector = style([text * 10], language)
            self.assertEqual(len(features), STYLE_DIMENSIONS)
            self.assertAlmostEqual(sum(x * x for x in vector), 1.0)
