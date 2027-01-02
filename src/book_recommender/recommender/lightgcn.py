"""LightGCN propagation, scoring, and Bayesian personalized ranking loss."""

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from .graph import Graph


class LightGCN(nn.Module):
    def __init__(self, graph: Graph, dimensions: int = 64, layers: int = 3, seed: int = 42):
        super().__init__()
        if layers < 0 or dimensions < 1:
            raise ValueError("Expected positive embedding dimensions and nonnegative layers")
        self.layers = layers
        self.reader_count = len(graph.readers)
        self.register_buffer("adjacency", graph.adjacency, persistent=False)
        self.embedding = nn.Parameter(torch.empty(graph.adjacency.size(0), dimensions))
        nn.init.normal_(self.embedding, std=0.1, generator=torch.Generator().manual_seed(seed))

    def forward(self) -> tuple[Tensor, Tensor]:
        current = total = self.embedding
        for _ in range(self.layers):
            current = torch.sparse.mm(self.adjacency, current)
            total = total + current
        return (total / (self.layers + 1)).split(
            [self.reader_count, self.embedding.size(0) - self.reader_count]
        )

    def bpr_loss(
        self, readers: Tensor, positives: Tensor, negatives: Tensor, l2: float = 1e-4
    ) -> Tensor:
        if readers.ndim != 1 or readers.shape != positives.shape or readers.shape != negatives.shape:
            raise ValueError("Expected equally sized vectors of reader, positive, and negative indices")
        if not readers.numel() or l2 < 0:
            raise ValueError("Expected a nonempty BPR batch and nonnegative regularization")
        users, items = self()
        margin = dot_score(users[readers], items[positives] - items[negatives])
        initial = self.embedding
        regularization = (
            initial[readers].square().sum()
            + initial[positives + self.reader_count].square().sum()
            + initial[negatives + self.reader_count].square().sum()
        )
        return softplus(-margin).mean() + l2 * regularization / (2 * readers.numel())


def dot_score(readers: Tensor, works: Tensor) -> Tensor:
    return (readers * works).sum(dim=-1)
