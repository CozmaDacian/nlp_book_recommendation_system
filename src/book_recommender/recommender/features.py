"""Work-level semantic, theme, sentiment and psycholinguistic profiles."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Protocol

from ..constants import BGE_MODEL, BGE_REVISION
from ..embeddings import BGEEmbedder, encode_checked
from ..themes import LABELS, MODEL, REVISION, ThemeClassifier
from .linguistic import LIWCDictionary, normalize_language

SENTIMENT = {
    "positive": ("positive reception", "o impresie pozitivă"),
    "negative": ("negative reception", "o impresie negativă"),
    "neutral": ("neutral reception", "o impresie neutră"),
    "mixed": ("mixed reception", "o impresie mixtă"),
}
SENTIMENT_PROMPTS = {"en": "This review expresses {}.", "ro": "Această recenzie exprimă {}."}


@dataclass(frozen=True)
class Evidence:
    source: str
    identifier: str
    language: str
    text: str


@dataclass(frozen=True)
class Feature:
    values: Mapping[str, float] | Sequence[float]
    version: str
    sources: tuple[tuple[str, str, str], ...]
    source_scores: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


class TextEncoder(Protocol):
    version: str

    def __call__(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class TextClassifier(Protocol):
    version: str

    def __call__(self, texts: Sequence[str], language: str) -> Sequence[Mapping[str, float]]: ...


class BGETextEncoder:
    version = f"{BGE_MODEL}:{BGE_REVISION}:research-v1"

    def __init__(self):
        self.encoder = BGEEmbedder()

    def __call__(self, texts):
        return encode_checked(self.encoder, BGE_MODEL, BGE_REVISION, texts, query=False)


class MultilingualClassifier:
    def __init__(self, backend: ThemeClassifier, *, sentiment: bool = False):
        self.backend = backend
        self.sentiment = sentiment
        self.version = f"{MODEL}:{REVISION}:{'sentiment' if sentiment else 'themes'}-v1"

    def __call__(self, texts, language):
        vocabulary = SENTIMENT if self.sentiment else LABELS
        labels = {translations[language == "ro"]: key for key, translations in vocabulary.items()}
        template = SENTIMENT_PROMPTS[language] if self.sentiment else None
        rows = self.backend.scores(list(texts), language, list(labels), template=template)
        output = []
        for row in rows:
            scores = {labels[label]: float(score) for label, score in zip(row["labels"], row["scores"], strict=True)}
            if set(scores) != set(labels.values()) or any(not 0 <= score <= 1 for score in scores.values()):
                raise ValueError("Classifier returned incomplete or invalid label scores")
            total = sum(scores.values())
            output.append({key: value / total for key, value in scores.items()}
                          if self.sentiment and total else scores)
        return output


def unit(vector: Sequence[float]) -> tuple[float, ...]:
    norm = sqrt(sum(value * value for value in vector))
    if not norm or not isfinite(norm):
        raise ValueError("Expected a finite nonzero embedding")
    return tuple(value / norm for value in vector)


def mean_categories(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    columns: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            columns[key].append(value)
    return {key: sum(values) / len(values) for key, values in sorted(columns.items())}


class FeatureExtractor:
    def __init__(
        self, *, semantic: TextEncoder | None = None, themes: TextClassifier | None = None,
        sentiment: TextClassifier | None = None, dictionaries: Mapping[str, LIWCDictionary] | None = None,
        detect: Callable[[str], str] | None = None,
    ):
        self.semantic = semantic
        self.themes = themes
        self.sentiment = sentiment
        self.dictionaries = dictionaries or {}
        self.detect = detect

    def extract(self, evidence: Sequence[Evidence]) -> dict[str, Feature]:
        prepared = []
        for item in evidence:
            body = item.text.strip()[:4000]
            if not body:
                continue
            language = normalize_language(item.language)
            if language == "und" and self.detect:
                language = normalize_language(self.detect(body))
            prepared.append(Evidence(item.source, item.identifier, language, body))
        grouped = {source: [item for item in prepared if item.source == source]
                   for source in ("description", "review")}
        result = {}
        for source, items in grouped.items():
            if self.semantic and items:
                vectors = []
                for start in range(0, len(items), 8):
                    batch = items[start:start + 8]
                    vectors.extend(unit(vector) for vector in self.semantic([item.text for item in batch]))
                if len(vectors) != len(items):
                    raise ValueError("Encoder returned an unexpected number of embeddings")
                pooled = unit(tuple(sum(column) for column in zip(*vectors, strict=True)))
                result[source] = Feature(pooled, self.semantic.version, evidence_refs(items))

        semantic_sources = [(result[source], weight) for source, weight in (("description", 18), ("review", 15))
                            if source in result]
        if semantic_sources:
            combined = unit(tuple(
                sum(value * weight for value, (_, weight) in zip(column, semantic_sources, strict=True))
                for column in zip(*(feature.values for feature, _ in semantic_sources), strict=True)
            ))
            refs = tuple(ref for feature, _ in semantic_sources for ref in feature.sources)
            result["content"] = Feature(combined, self.semantic.version, refs)

        for key, classifier, items in (
            ("theme", self.themes, prepared), ("sentiment", self.sentiment, grouped["review"])
        ):
            if classifier:
                feature = self.classify(classifier, items)
                if feature:
                    result[key] = feature
        if self.dictionaries:
            scored = [(self.dictionaries[item.language], item) for item in grouped["review"]
                      if item.language in self.dictionaries]
            observed = [(dictionary, item, dictionary(item.text)) for dictionary, item in scored]
            observed = [(dictionary, item, values) for dictionary, item, values in observed if values]
            if observed:
                versions = sorted({dictionary.version for dictionary, _, _ in observed})
                result["liwc"] = Feature(
                    mean_categories([values for _, _, values in observed]),
                    "|".join(versions), evidence_refs([item for _, item, _ in observed]),
                )
        return result

    @staticmethod
    def classify(classifier: TextClassifier, items: Sequence[Evidence]) -> Feature | None:
        scores, used = [], []
        by_source = defaultdict(list)
        for language in ("ro", "en"):
            bucket = [item for item in items if item.language == language]
            if bucket:
                rows = classifier([item.text[:1200] for item in bucket], language)
                if len(rows) != len(bucket):
                    raise ValueError("Classifier returned an unexpected number of scores")
                scores.extend(rows)
                used.extend(bucket)
                for item, row in zip(bucket, rows, strict=True):
                    by_source[item.source].append(row)
        if scores:
            return Feature(
                mean_categories(scores), classifier.version, evidence_refs(used),
                {source: mean_categories(rows) for source, rows in by_source.items()},
            )
        return None


def evidence_refs(items: Sequence[Evidence]) -> tuple[tuple[str, str, str], ...]:
    return tuple((item.source, item.identifier, item.language) for item in items)
