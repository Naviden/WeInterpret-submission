"""Types shared across packages: the dimension-to-label mapping and the protocols
for embedding models and sense strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Protocol, Sequence, runtime_checkable

import numpy as np

# A semantic label attached to a dimension, with a score. Higher = stronger.
Label = tuple[str, float]

# Score inversions smaller than this are float64 noise, not a ranking error.
SCORE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class DimensionMapping:
    """dimension -> labels ranked by descending score; `n_dims` is the full
    dimensionality of the space.
    """

    labels: dict[int, list[Label]]
    n_dims: int
    method: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for dim, labs in self.labels.items():
            if not isinstance(dim, (int, np.integer)):
                raise TypeError(f"dimension keys must be int, got {type(dim)!r}")
            if not 0 <= int(dim) < self.n_dims:
                raise ValueError(f"dimension {dim} out of range for n_dims={self.n_dims}")
            # Ordering is checked with a tolerance. Producers may legitimately
            # break score ties on a secondary key (label name) so that rankings
            # do not depend on float64 summation order; that can leave adjacent
            # scores inverted at the 1e-16 level while the ranking is correct.
            scores = [s for _, s in labs]
            for earlier, later in zip(scores, scores[1:]):
                if later - earlier > SCORE_TOLERANCE:
                    raise ValueError(
                        f"labels for dim {dim} are not sorted by descending score: "
                        f"{earlier!r} followed by {later!r}"
                    )

    # -- accessors ---------------------------------------------------------

    def top_labels(self, dim: int, k: int = 1) -> list[str]:
        return [name for name, _ in self.labels.get(int(dim), [])[:k]]

    def label_set(self, dim: int, k: int | None = None) -> set[str]:
        labs = self.labels.get(int(dim), [])
        return {name for name, _ in (labs if k is None else labs[:k])}

    @property
    def covered_dims(self) -> list[int]:
        """Dimensions that received at least one label, ascending."""
        return sorted(d for d, labs in self.labels.items() if labs)

    @property
    def coverage(self) -> float:
        """Fraction of the embedding space that received any label."""
        return len(self.covered_dims) / self.n_dims if self.n_dims else 0.0

    def restricted_to(self, dims: Iterable[int]) -> "DimensionMapping":
        keep = {int(d) for d in dims}
        return DimensionMapping(
            labels={d: v for d, v in self.labels.items() if d in keep},
            n_dims=self.n_dims,
            method=self.method,
            metadata={**self.metadata, "restricted": True},
        )

    def to_records(self) -> list[dict[str, Any]]:
        """Flat, JSON-friendly form for result files."""
        return [
            {"dimension": d, "rank": i, "label": name, "score": float(score)}
            for d in sorted(self.labels)
            for i, (name, score) in enumerate(self.labels[d])
        ]


# -- component interfaces --------------------------------------------------
#
# These are Protocols rather than base classes: a component only has to have the
# right shape, so third-party objects can satisfy them without subclassing.


@runtime_checkable
class EmbeddingModel(Protocol):
    """A source of word vectors."""

    name: str

    @property
    def n_dims(self) -> int: ...

    def encode(self, words: Sequence[str]) -> np.ndarray:
        """Return an (len(words), n_dims) array. Rows for unknown words are NaN."""


@runtime_checkable
class SenseStrategy(Protocol):
    """Turns a word pair into a path of sense labels through WordNet."""

    name: str

    def path(self, word1: str, word2: str) -> list[str] | None:
        """Sense chain from word1 to word2, or None when no path exists."""






@runtime_checkable
class Mapper(Protocol):
    """Produces a DimensionMapping. WeInterpret and every baseline implement it."""

    name: str

    def fit(self, **kwargs: Any) -> DimensionMapping: ...


@runtime_checkable
class Evaluator(Protocol):
    """Scores a DimensionMapping. Returns a flat metric dict."""

    name: str

    def evaluate(self, mapping: DimensionMapping, **kwargs: Any) -> dict[str, float]: ...


def iter_labels(mapping: DimensionMapping) -> Iterator[tuple[int, str, float]]:
    for dim in sorted(mapping.labels):
        for name, score in mapping.labels[dim]:
            yield dim, name, score
