"""Disjoint discovery and evaluation vocabularies.

Disjointness is enforced at the word level, which implies that no evaluation
pair (both words from the evaluation side) is a discovery pair.
`leakage_report()` returns the evidence for the record.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class VocabularySplit:
    """A seeded partition of a vocabulary into discovery and evaluation words."""

    discovery: tuple[str, ...]
    evaluation: tuple[str, ...]
    seed: int
    discovery_fraction: float

    def __post_init__(self) -> None:
        overlap = set(self.discovery) & set(self.evaluation)
        if overlap:
            raise ValueError(
                f"discovery and evaluation vocabularies overlap on {len(overlap)} "
                f"word(s), e.g. {sorted(overlap)[:5]}"
            )

    # -- pairs -------------------------------------------------------------

    def discovery_pairs(self) -> list[tuple[str, str]]:
        """Pairs used to build the mapping."""
        return list(itertools.combinations(sorted(self.discovery), 2))

    def evaluation_pairs(self) -> list[tuple[str, str]]:
        """Pairs used only to measure. Disjoint from `discovery_pairs()`."""
        return list(itertools.combinations(sorted(self.evaluation), 2))

    # -- evidence ----------------------------------------------------------

    def leakage_report(self) -> dict[str, Any]:
        """Everything needed to demonstrate the two sets cannot overlap."""
        discovery_words = set(self.discovery)
        evaluation_words = set(self.evaluation)
        discovery_pairs = {tuple(sorted(p)) for p in self.discovery_pairs()}
        evaluation_pairs = {tuple(sorted(p)) for p in self.evaluation_pairs()}
        shared_pairs = discovery_pairs & evaluation_pairs
        return {
            "n_discovery_words": len(discovery_words),
            "n_evaluation_words": len(evaluation_words),
            "shared_words": sorted(discovery_words & evaluation_words),
            "n_shared_words": len(discovery_words & evaluation_words),
            "n_discovery_pairs": len(discovery_pairs),
            "n_evaluation_pairs": len(evaluation_pairs),
            "n_shared_pairs": len(shared_pairs),
            "disjoint": not (discovery_words & evaluation_words) and not shared_pairs,
            "seed": self.seed,
            "discovery_fraction": self.discovery_fraction,
        }

    def as_dict(self) -> dict[str, Any]:
        report = self.leakage_report()
        return {k: v for k, v in report.items() if k != "shared_words"}


def split_vocabulary(
    words: Sequence[str], *, seed: int = 0, discovery_fraction: float = 0.6
) -> VocabularySplit:
    """Partition `words` into disjoint discovery and evaluation sets.

    A pure function of `(sorted words, seed, fraction)`, so any run rebuilds the
    identical split from its recorded seed.
    """
    unique = sorted(set(words))
    if len(unique) < 4:
        raise ValueError(f"need at least 4 distinct words to split, got {len(unique)}")
    if not 0 < discovery_fraction < 1:
        raise ValueError(f"discovery_fraction must lie in (0,1), got {discovery_fraction}")

    order = np.random.default_rng(seed).permutation(len(unique))
    cut = int(len(unique) * discovery_fraction)
    cut = min(max(cut, 2), len(unique) - 2)  # both sides need >= 2 words for a pair
    return VocabularySplit(
        discovery=tuple(sorted(unique[i] for i in order[:cut])),
        evaluation=tuple(sorted(unique[i] for i in order[cut:])),
        seed=seed,
        discovery_fraction=discovery_fraction,
    )


def assert_disjoint(split: VocabularySplit) -> dict[str, Any]:
    """Raise unless the split is provably leak-free. Returns the evidence."""
    report = split.leakage_report()
    if not report["disjoint"]:
        raise ValueError(
            "LEAKAGE: discovery and evaluation overlap - "
            f"{report['n_shared_words']} shared word(s), "
            f"{report['n_shared_pairs']} shared pair(s). "
            "Evaluation on pairs that shaped the mapping is circular."
        )
    return report
