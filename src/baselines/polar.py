"""POLAR (Mathew et al., WWW 2020): interpretable polar dimensions.

Each interpretable dimension is an antonym pair (hot-cold, ...). The axis is
the difference of the two word vectors, a set of N axes is selected from a
larger pool, and every embedding is re-expressed in the coordinates of those
axes by least squares, which is the paper's projection when the axes are not
orthogonal. The polar coordinates are the interpretable object.

Antonym pairs come from WordNet lemma antonymy across all parts of speech,
restricted to pairs the model can embed. Axis selection follows the paper's
variance criterion: keep the N axes along which the (unlabelled) vocabulary
varies most. No label or evaluation word is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PolarConfig:
    n_axes: int = 500
    selection: str = "variance"
    seed: int = 0


def wordnet_antonym_pairs() -> list[tuple[str, str]]:
    from nltk.corpus import wordnet as wn
    pairs = set()
    for synset in wn.all_synsets():
        for lemma in synset.lemmas():
            for antonym in lemma.antonyms():
                if antonym.name() != lemma.name():          # WordNet has a few self-antonyms
                    pairs.add(tuple(sorted((lemma.name(), antonym.name()))))
    return sorted(pairs)


class Polar:
    def __init__(self, config: PolarConfig):
        self.config = config
        self.axes: np.ndarray | None = None          # (N, d) unit axes
        self.pairs: list[tuple[str, str]] = []
        self.projection: np.ndarray | None = None    # (d, N) = pinv(axes)

    def fit(self, pair_vectors: np.ndarray, pairs: list[tuple[str, str]],
            reference: np.ndarray) -> "Polar":
        """`pair_vectors` is (P, 2, d); `reference` the unlabelled vocabulary matrix."""
        axes = pair_vectors[:, 0, :] - pair_vectors[:, 1, :]
        norms = np.linalg.norm(axes, axis=1)
        keep = norms > 1e-8
        axes, pairs = axes[keep] / norms[keep, None], [p for p, k in zip(pairs, keep) if k]
        if self.config.selection == "variance":
            variance = (reference @ axes.T).var(axis=0)
            order = np.argsort(-variance, kind="stable")[: self.config.n_axes]
        else:
            order = np.random.default_rng(self.config.seed).permutation(len(axes))[: self.config.n_axes]
        order = np.sort(order)
        self.axes = axes[order]
        self.pairs = [pairs[int(i)] for i in order]
        self.projection = np.linalg.pinv(self.axes)
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(matrix, dtype=np.float64) @ self.projection
