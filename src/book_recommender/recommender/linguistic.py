"""Language identification and locally supplied LIWC dictionaries."""

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path


def normalize_language(value: str | None) -> str:
    tag = (value or "").strip().lower().replace("_", "-").split("-")[0]
    return {"eng": "en", "ron": "ro", "rum": "ro", "rom": "ro"}.get(tag, tag or "und")


class FastTextLanguage:
    def __init__(self, path: Path, minimum_confidence: float = 0.8):
        import fasttext

        self.model = fasttext.load_model(str(path))
        self.minimum_confidence = minimum_confidence
        with path.open("rb") as stream:
            self.version = f"fasttext:{hashlib.file_digest(stream, 'sha256').hexdigest()}"

    def __call__(self, text: str) -> str:
        # Lists also work with fastText wheels that expect NumPy 1.x for single strings.
        labels, scores = self.model.predict([" ".join(text.split())], k=1)
        if labels[0] and scores[0][0] >= self.minimum_confidence:
            return normalize_language(labels[0][0].removeprefix("__label__"))
        return "und"


class LIWCDictionary:
    """Parse the standard %-delimited category and word sections of a LIWC file."""

    def __init__(self, path: Path, aliases: dict[str, str] | None = None, encoding: str = "utf-8-sig"):
        payload = path.read_bytes()
        self.version = f"liwc:{hashlib.sha256(payload).hexdigest()}"
        self.categories: set[str] = set()
        self.exact: dict[str, set[str]] = {}
        self.prefixes: dict[str, set[str]] = {}
        names = {}
        section = 0
        aliases = aliases or {}
        for line in payload.decode(encoding).splitlines():
            if line.strip() == "%":
                section += 1
                continue
            if not line.strip():
                continue
            word, *columns = line.lower().split()
            if section == 1 and columns:
                name = "_".join(columns)
                names[word] = aliases.get(name, name)
            elif section == 2 and columns:
                if any(category not in names for category in columns):
                    raise ValueError(f"Unknown category in LIWC entry {word!r}")
                pattern = unicodedata.normalize("NFC", word)
                destination = self.prefixes if pattern.endswith("*") else self.exact
                destination.setdefault(pattern.removesuffix("*"), set()).update(names[key] for key in columns)
            else:
                raise ValueError("Invalid LIWC dictionary section")
        self.categories.update(names.values())
        if not self.categories or not (self.exact or self.prefixes):
            raise ValueError("LIWC dictionary has no categories or word entries")

    def __call__(self, text: str) -> dict[str, float]:
        tokens = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", unicodedata.normalize("NFC", text.lower()))
        if not tokens:
            return {}
        counts: Counter[str] = Counter()
        for word, count in Counter(tokens).items():
            matches = set(self.exact.get(word, ()))
            for end in range(1, len(word) + 1):
                matches.update(self.prefixes.get(word[:end], ()))
            for category in matches:
                counts[category] += count
        return {key: counts[key] / len(tokens) for key in sorted(self.categories)}
