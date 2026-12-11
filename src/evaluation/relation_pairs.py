"""Held-out evaluation pairs and relation extraction for the relation comparison.

A relation is an adjacent pair of named nodes on a WordNet path. Evaluation
pairs carry their path, their cosine distance under the base model and a lemma
frequency proxy, which are used to match negatives to positives.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine distance between two equally shaped matrices."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denominator = na * nb
    similarity = np.divide(
        np.sum(a * b, axis=1), denominator, out=np.zeros(len(a)), where=denominator > 0
    )
    return 1.0 - similarity


def lemma_frequency(word: str) -> int:
    """WordNet lemma count - an offline frequency proxy used for matching."""
    from nltk.corpus import wordnet as wn

    return sum(lemma.count() for s in wn.synsets(word) for lemma in s.lemmas()
               if lemma.name() == word)


def invert_mapping_to_relations(mapping) -> dict[tuple[str, str], list[int]]:
    """Distinct relation label -> sorted dimensions carrying it (a mapping may assign
    one relation to several dimensions; the relation is the unit)."""
    grouped: dict[tuple[str, str], set[int]] = {}
    for dim in mapping.covered_dims:
        labels = mapping.top_labels(dim, 1)
        relation = relation_of(labels[0]) if labels else None
        if relation is None:
            continue
        grouped.setdefault(relation, set()).add(int(dim))
    return {relation: sorted(dims) for relation, dims in grouped.items()}


def relation_discovery_score(mapping, relation, dims) -> float:
    """Discovery-only score used to rank relations for selection.

    The best label score the relation achieves on any of its dimensions, from the
    discovery mapping only.
    """
    label = "|".join(relation)
    best = float("-inf")
    for dim in dims:
        for name, score in mapping.labels.get(int(dim), []):
            if name == label:
                best = max(best, float(score))
    return best if best > float("-inf") else 0.0


def rank_relations(mapping) -> list[tuple[tuple[str, str], list[int], float]]:
    """All relations ordered by discovery score, ties broken deterministically.

    Ties are broken on the label text.
    """
    relations = invert_mapping_to_relations(mapping)
    scored = [
        (relation, dims, relation_discovery_score(mapping, relation, dims))
        for relation, dims in relations.items()
    ]
    scored.sort(key=lambda item: (-item[2], "|".join(item[0])))
    return scored


def relation_of(label: str) -> tuple[str, str] | None:
    """`"a|b"` -> `("a", "b")`, the adjacent sense pair the label denotes."""
    parts = [p.strip() for p in str(label).split("|") if p.strip()]
    return (parts[0], parts[1]) if len(parts) == 2 else None


def path_contains_relation(path: Sequence[str], relation: tuple[str, str]) -> bool:
    """True when `relation` appears as an adjacent step in `path`, either way round."""
    target = tuple(sorted(relation))
    return any(
        tuple(sorted((path[i], path[i + 1]))) == target for i in range(len(path) - 1)
    )


@dataclass
class EvaluationPair:
    """One held-out pair with everything needed to match and measure it."""

    word1: str
    word2: str
    path: list[str]
    baseline_distance: float
    frequency: int

    @property
    def path_length(self) -> int:
        return len(self.path)

    def key(self) -> tuple[str, str]:
        return (self.word1, self.word2)


def build_evaluation_pairs(pairs, senses, model) -> list[EvaluationPair]:
    """Attach path, baseline cosine distance and frequency to each held-out pair."""
    kept, w1, w2 = [], [], []
    for a, b in pairs:
        path = senses.path(a, b)
        if path:
            kept.append((a, b, list(path)))
            w1.append(a)
            w2.append(b)
    if not kept:
        return []

    left = model.encode(w1)
    right = model.encode(w2)
    usable = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
    distances = cosine_distance(left, right)

    out = []
    for (a, b, path), ok, d in zip(kept, usable, distances):
        if not ok:
            continue
        out.append(
            EvaluationPair(a, b, path, float(d), lemma_frequency(a) + lemma_frequency(b))
        )
    return out
