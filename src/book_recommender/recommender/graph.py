"""Chronological interactions and sparse reader–work graphs."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from random import Random

import torch
from torch import Tensor

Reader = tuple[str, str]


@dataclass(frozen=True)
class Interaction:
    reader: Reader
    work_id: int
    occurred_at: datetime
    rating: float


def chronological_split(events: Iterable[Interaction]):
    """Split globally at roughly 80/10/10 without dividing timestamp ties."""
    ordered = sorted(events, key=lambda event: event.occurred_at)
    if not ordered:
        return [], [], []
    validation_start = ordered[len(ordered) * 8 // 10].occurred_at
    test_start = ordered[len(ordered) * 9 // 10].occurred_at
    training, validation, test = [], [], []
    for event in ordered:
        if event.occurred_at < validation_start:
            training.append(event)
        elif event.occurred_at < test_start:
            validation.append(event)
        else:
            test.append(event)
    return training, validation, test


@dataclass(frozen=True)
class Graph:
    readers: dict[Reader, int]
    works: dict[int, int]
    observed: dict[int, set[int]]
    edges: Tensor
    adjacency: Tensor

    def sample_negative(self, reader_index: int, random: Random) -> int | None:
        """Sample uniformly from the unobserved catalog using a rank in its complement."""
        observed = self.observed[reader_index]
        available = len(self.works) - len(observed)
        if not available:
            return None
        # Rejection sampling is fast for sparse readers. Bound the work for dense ones.
        for _ in range(16):
            candidate = random.randrange(len(self.works))
            if candidate not in observed:
                return candidate
        candidate = random.randrange(available)
        for seen in sorted(observed):
            if seen > candidate:
                break
            candidate += 1
        return candidate


def build_graph(events: Iterable[Interaction], work_ids: Iterable[int] = ()) -> Graph:
    positive: set[tuple[Reader, int]] = set()
    seen: dict[Reader, set[int]] = defaultdict(set)
    catalog = set(work_ids)
    for event in events:
        catalog.add(event.work_id)
        seen[event.reader].add(event.work_id)
        if event.rating >= 4:
            positive.add((event.reader, event.work_id))
    readers = {reader: index for index, reader in enumerate(sorted(seen))}
    works = {work: index for index, work in enumerate(sorted(catalog))}
    observed = {readers[reader]: {works[work] for work in books} for reader, books in seen.items()}
    edges = torch.tensor(
        [(readers[reader], works[book]) for reader, book in sorted(positive)], dtype=torch.long
    ).reshape(-1, 2)
    user_nodes = edges[:, 0]
    item_nodes = edges[:, 1] + len(readers)
    source = torch.cat((user_nodes, item_nodes))
    target = torch.cat((item_nodes, user_nodes))
    node_count = len(readers) + len(works)
    degrees = torch.bincount(source, minlength=node_count).float().clamp_min(1).rsqrt()
    adjacency = torch.sparse_coo_tensor(
        torch.stack((source, target)), degrees[source] * degrees[target], (node_count, node_count)
    ).coalesce()
    return Graph(readers, works, observed, edges, adjacency)
