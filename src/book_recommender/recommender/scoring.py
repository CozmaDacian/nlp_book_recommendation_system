"""Compare LightGCN with progressively richer content and reception signals."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, sqrt

import torch

from .features import Feature, mean_categories
from .graph import Graph, Reader

WEIGHTS = {"lightgcn": 0.50, "description": 0.18, "review": 0.15,
           "theme": 0.10, "sentiment": 0.05, "liwc": 0.02}
EXPERIMENTS = {
    "E1": ("lightgcn",),
    "E2": ("lightgcn", "description", "review"),
    "E3": ("lightgcn", "description", "review", "theme"),
    "E4": ("lightgcn", "description", "review", "theme", "sentiment"),
    "E5": tuple(WEIGHTS),
}


@dataclass(frozen=True)
class RankedWork:
    work_id: int
    score: float
    contributions: dict[str, float]


def cosine(left, right) -> float | None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = sorted(left.keys() & right.keys())
        return cosine([left[key] for key in keys], [right[key] for key in keys])
    if len(left) != len(right):
        return None
    scale = sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    if scale:
        similarity = sum(a * b for a, b in zip(left, right, strict=True)) / scale
        return (max(-1.0, min(1.0, similarity)) + 1.0) / 2.0
    return None


def comparison_scores(
    signals: Mapping[int, Mapping[str, float]], *, limit: int = 10,
    weights: Mapping[str, float] = WEIGHTS,
) -> dict[str, list[RankedWork]]:
    if limit < 1:
        raise ValueError("Expected a positive result limit")
    if any(key not in WEIGHTS or not isfinite(value) or value < 0 for key, value in weights.items()):
        raise ValueError("Expected finite nonnegative weights for known signals")
    outputs = {}
    for experiment, enabled in EXPERIMENTS.items():
        ranked = []
        for work_id, scores in signals.items():
            present = {key: weights[key] for key in enabled if key in scores and weights.get(key, 0) > 0}
            if not present:
                continue
            weight_sum = sum(present.values())
            shares = {key: value / weight_sum for key, value in present.items()}
            if shares.get("liwc", 0) > 0.10:
                remaining = weight_sum - present["liwc"]
                shares = {key: 0.90 * value / remaining for key, value in present.items() if key != "liwc"}
                shares["liwc"] = 0.10
            contributions = {key: shares[key] * scores[key] for key in shares}
            ranked.append(RankedWork(work_id, sum(contributions.values()), contributions))
        outputs[experiment] = sorted(ranked, key=lambda row: (-row.score, row.work_id))[:limit]
    return outputs


def compare_for_reader(
    graph: Graph, reader: Reader, reader_vectors: torch.Tensor, work_vectors: torch.Tensor,
    profiles: Mapping[int, Mapping[str, Feature]], *, candidates: Sequence[int] | None = None,
    limit: int = 10, weights: Mapping[str, float] = WEIGHTS,
) -> dict[str, list[RankedWork]]:
    """Rank unseen works using supplied collaborative embeddings and historical work profiles."""
    reader_index = graph.readers[reader]
    work_ids = {index: work for work, index in graph.works.items()}
    active = set(graph.edges[:, 1].tolist())
    liked_edges = graph.edges[graph.edges[:, 0] == reader_index, 1]
    liked = {work_ids[work] for work in liked_edges.tolist()}
    eligible = {work for work in (graph.works if candidates is None else candidates)
                if work in graph.works and graph.works[work] not in graph.observed[reader_index]}
    warm = sorted(work for work in eligible if graph.works[work] in active)
    signals = defaultdict(dict)
    if warm:
        indexes = [graph.works[work] for work in warm]
        with torch.no_grad():
            values = (work_vectors[indexes] @ reader_vectors[reader_index]).tolist()
        low, high = min(values), max(values)
        for work, value in zip(warm, values, strict=True):
            signals[work]["lightgcn"] = (value - low) / (high - low) if high > low else 0.5
    add_content_signals(signals, eligible, liked, profiles)
    return comparison_scores(signals, limit=limit, weights=weights)


def add_content_signals(signals, eligible, liked, profiles):
    grouped = defaultdict(list)
    for work in sorted(liked):
        for key, feature in profiles.get(work, {}).items():
            if key in WEIGHTS:
                grouped[key].append(feature.values)
    reader_profile = {
        key: mean_categories(rows) if isinstance(rows[0], Mapping)
        else tuple(sum(column) / len(rows) for column in zip(*rows, strict=True))
        for key, rows in grouped.items()
    }
    for work in eligible:
        for key, feature in profiles.get(work, {}).items():
            if key in reader_profile:
                similarity = cosine(reader_profile[key], feature.values)
                if similarity is not None:
                    signals[work][key] = similarity
