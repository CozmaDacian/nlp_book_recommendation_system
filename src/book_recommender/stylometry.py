"""CPU writing-style features for Romanian and English."""
import math
import re
import statistics
import unicodedata

from .constants import STYLE_DIMENSIONS


def style(texts, language):
    body = unicodedata.normalize("NFC", "\n".join(texts))
    words = re.findall(r"[^\W\d_]+", body.casefold())
    if len(words) < 50:
        return None
    sentence_lengths = [len(part.split()) for part in re.split(r"[.!?]+", body) if part.strip()]
    n = len(words)
    pronouns = {"ro": {"eu", "mie", "noi", "nouă", "meu", "nostru"},
                "en": {"i", "me", "my", "we", "us", "our"}}[language]
    conjunctions = {"ro": {"și", "iar", "dar", "sau", "că", "deși"},
                    "en": {"and", "but", "or", "that", "although", "yet"}}[language]
    features = {
        "mean_sentence": statistics.mean(sentence_lengths) / 40,
        "sentence_variation": statistics.pstdev(sentence_lengths) / 35,
        "mean_word": statistics.mean(map(len, words)) / 12,
        "long_words": sum(len(word) >= 8 for word in words) / n,
        "short_words": sum(len(word) <= 3 for word in words) / n,
        "lexical_diversity_40": statistics.mean(
            len(set(words[i:i + 40])) / 40 for i in range(0, n - 39, 20)
        ),
        **{key: 10 * body.count(symbol) / n for key, symbol in {
            "comma": ",", "semicolon": ";", "colon": ":", "question": "?",
            "exclamation": "!", "dialogue_dash": "—", "quote": '"',
        }.items()},
        "first_person": sum(word in pronouns for word in words) / n,
        "conjunctions": sum(word in conjunctions for word in words) / n,
        "short_sentences": sum(value <= 6 for value in sentence_lengths) / len(sentence_lengths),
    }
    vector = [min(1.0, value) for value in features.values()]
    magnitude = math.sqrt(sum(value * value for value in vector))
    return features, [value / magnitude for value in vector]
