"""The WeInterpret pipeline used by the relation comparison (Section 5.2):

    words -> embeddings -> dimension differences
          -> WordNet paths -> frequency matrix
          -> RSCA -> dimension-relation mapping

The arithmetic matches scripts/build_mapping.py; the embedding model and the
sense strategy are passed in.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.contracts import DimensionMapping, EmbeddingModel, SenseStrategy
from src.weinterpret import rsca as rsca_mod

ProgressFn = Callable[[Any, str], Any]

# Decimal places used when comparing label scores for ranking. Differences below
# this are float64 reordering noise, not signal.
_RANK_PRECISION = 10


def _no_progress(iterable: Any, _desc: str = "") -> Any:
    return iterable


# -- stage 3 ---------------------------------------------------------------


def dimension_differences(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
    """Element-wise absolute difference between paired vectors."""
    return np.abs(np.asarray(vectors_a) - np.asarray(vectors_b))


def top_percent_dims(differences: np.ndarray, percent: float) -> list[int]:
    """1-based indices of the differences at or above the (100 - percent)th percentile
    (ties at the threshold are all included).
    """
    threshold = np.percentile(differences, 100 - percent)
    return [int(i) + 1 for i in np.where(differences >= threshold)[0]]


# -- stage 4 ---------------------------------------------------------------


def overlapping_pairs(path: Sequence[str]) -> list[list[str]]:
    """Adjacent pairs along a path."""
    return [list(path[i : i + 2]) for i in range(len(path) - 1)]


def build_frequency_matrix(
    paths: Sequence[Sequence[str]],
    flagged_dims: Sequence[Sequence[int]],
) -> pd.DataFrame:
    """Count how often each relation (unordered adjacent node pair) co-occurs with each
    flagged dimension. Two-level index (the relation's two nodes), one integer
    column per 1-based dimension.
    """
    counts: dict[tuple[str, str], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for path, dims in zip(paths, flagged_dims):
        pairs = overlapping_pairs(path)
        for dim in dims:
            for pair in pairs:
                counts[tuple(sorted(pair))][dim] += 1

    if not counts:
        return pd.DataFrame()

    matrix = pd.DataFrame(counts).fillna(0).astype(int).T
    return matrix.reindex(sorted(matrix.columns), axis=1)


def filter_by_min_count(frame: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """Keep relations whose largest count exceeds `min_count` (strict `>`)."""
    numeric = frame.select_dtypes(include=[np.number]).columns
    return frame[frame[numeric].max(axis=1) > min_count]


# -- stage 5 ---------------------------------------------------------------


def top_levels_by_column(
    frame: pd.DataFrame, threshold: float, tie_tolerance: float = 0.0
) -> pd.DataFrame:
    """For each dimension, the relations within `threshold` (delta) of its maximum.

    Expects `level_0` and `level_1` as the first two columns. `tie_tolerance`
    widens the cutoff by a negligible amount to absorb float64 noise.
    """
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for col in frame.columns[2:]:
        max_value = frame[col].max()
        for idx in frame[frame[col] >= (max_value - threshold - tie_tolerance)].index:
            key = (frame.loc[idx, "level_0"], frame.loc[idx, "level_1"])
            entry = result.setdefault(
                key, {"level_0": key[0], "level_1": key[1], "flagged_columns": []}
            )
            entry["flagged_columns"].append(col)

    if not result:
        return pd.DataFrame(columns=["level_0", "level_1", "flagged_columns"])

    out = pd.DataFrame(
        [
            {
                "level_0": e["level_0"],
                "level_1": e["level_1"],
                "flagged_columns": ", ".join(map(str, e["flagged_columns"])),
            }
            for e in result.values()
        ]
    )
    out["num_columns"] = out["flagged_columns"].apply(lambda x: len(x.split(", ")))
    return out.sort_values("num_columns", ascending=False).drop("num_columns", axis=1)


def mapping_from_peculiar_frame(
    peculiar: pd.DataFrame,
    scores: pd.DataFrame | None,
    n_dims: int,
    *,
    method: str = "weinterpret",
    metadata: dict[str, Any] | None = None,
) -> DimensionMapping:
    """Invert the peculiar table into the common `dimension -> labels` contract.

    The peculiar table is sense-pair-major (one row per pair, listing the
    dimensions it tops). Every downstream consumer wants the transpose. Labels
    are scored by the normalized value when `scores` is supplied, so that the
    ranking is meaningful rather than arbitrary.
    """
    # scores are looked up by sense pair: the two frames have unrelated row orders
    by_pair: dict[tuple[str, str], Any] = {}
    if scores is not None and {"level_0", "level_1"} <= set(scores.columns):
        numeric = scores.drop(columns=["level_0", "level_1"])
        for pos, (l0, l1) in enumerate(zip(scores["level_0"], scores["level_1"])):
            by_pair[(l0, l1)] = numeric.iloc[pos]

    labels: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for _, row in peculiar.iterrows():
        flagged = str(row["flagged_columns"]).strip()
        if not flagged:
            continue
        pair = (row["level_0"], row["level_1"])
        label = f"{pair[0]}|{pair[1]}"
        row_scores = by_pair.get(pair)
        for token in flagged.split(", "):
            try:
                dim = int(token)
            except ValueError:
                continue
            score = 1.0
            if row_scores is not None:
                try:
                    value = float(row_scores[dim])
                    score = value if np.isfinite(value) else 1.0
                except (KeyError, TypeError, ValueError):
                    score = 1.0
            # Dimensions are 1-indexed inside the algorithm; the public contract
            # is 0-indexed so that a mapping can index an embedding directly.
            labels[dim - 1].append((label, score))

    # descending score (rounded, so float64 summation noise cannot reorder ties),
    # ties broken by label name
    ranked = {
        dim: sorted(items, key=lambda kv: (-round(kv[1], _RANK_PRECISION), kv[0]))
        for dim, items in labels.items()
        if 0 <= dim < n_dims
    }
    return DimensionMapping(
        labels=ranked, n_dims=n_dims, method=method, metadata=metadata or {}
    )


# -- configuration and result ---------------------------------------------


@dataclass(frozen=True)
class WeInterpretConfig:
    """Pipeline parameters: top_percent (rho), min_count (tau), top_threshold (delta)."""

    top_percent: float = 5.0
    min_count: int = 100
    normalization: str = "rsca"
    top_threshold: float = 0.05
    # widens the delta cutoff by a negligible amount to absorb float64 noise
    tie_tolerance: float = 0.0
    # optional variance filter of the mapping pipeline (off by default)
    apply_variance_filter: bool = False
    variance_threshold: float = 0.5
    variance_top_n: int = 10_000

    def as_dict(self) -> dict[str, Any]:
        return {
            "top_percent": self.top_percent,
            "min_count": self.min_count,
            "normalization": self.normalization,
            "top_threshold": self.top_threshold,
            "tie_tolerance": self.tie_tolerance,
            "apply_variance_filter": self.apply_variance_filter,
            "variance_threshold": self.variance_threshold,
            "variance_top_n": self.variance_top_n,
        }


@dataclass
class PipelineResult:
    """Everything a run produced, including what it silently dropped."""

    mapping: DimensionMapping
    peculiar: pd.DataFrame
    normalized: pd.DataFrame
    frequency_matrix: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


# -- the pipeline ----------------------------------------------------------


def run(
    words: Sequence[str],
    model: EmbeddingModel,
    senses: SenseStrategy,
    config: WeInterpretConfig | None = None,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    progress: ProgressFn = _no_progress,
) -> PipelineResult:
    """Run the five stages end to end.

    Parameters
    ----------
    words
        Vocabulary to interpret. Pairs are drawn from it unless `pairs` is given.
    model
        Any `EmbeddingModel`. Transformations wrap a model to change the space.
    senses
        Any `SenseStrategy`. This is where MFS vs. alternative WSD is chosen.
    pairs
        Explicit word pairs, bypassing combination generation. Used by stability
        runs that need to hold the pair set fixed across conditions.
    """
    config = config or WeInterpretConfig()

    if pairs is None:
        from itertools import combinations

        pairs = list(combinations(sorted(set(words)), 2))

    # Stage 4a: WordNet paths; pairs without a path are counted in `stats`.
    kept: list[tuple[str, str, list[str]]] = []
    failures = 0
    for word1, word2 in progress(pairs, "WordNet paths"):
        try:
            path = senses.path(word1, word2)
        except Exception:
            path = None
        if path:
            kept.append((word1, word2, list(path)))
        else:
            failures += 1

    stats: dict[str, Any] = {
        "n_words": len(set(words)),
        "n_pairs_considered": len(pairs),
        "n_pairs_with_path": len(kept),
        "n_pairs_dropped_no_path": failures,
        "path_success_rate": len(kept) / len(pairs) if pairs else 0.0,
    }

    if not kept:
        empty = pd.DataFrame()
        return PipelineResult(
            mapping=DimensionMapping({}, model.n_dims, "weinterpret"),
            peculiar=pd.DataFrame(columns=["level_0", "level_1", "flagged_columns"]),
            normalized=empty,
            frequency_matrix=empty,
            stats={**stats, "reason": "no word pair had a WordNet path"},
        )

    # Stages 1-3: embeddings, then the dimensions on which each pair differs most.
    left = model.encode([w for w, _, _ in kept])
    right = model.encode([w for _, w, _ in kept])
    finite = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
    if not finite.all():
        kept = [row for row, ok in zip(kept, finite) if ok]
        left, right = left[finite], right[finite]
        stats["n_pairs_dropped_oov"] = int((~finite).sum())
    if not kept:
        raise ValueError(
            f"model {model.name!r} produced no usable vectors for any word pair"
        )

    differences = dimension_differences(left, right)
    flagged = [top_percent_dims(row, config.top_percent) for row in differences]

    # Stage 4b: frequency matrix over adjacent sense pairs.
    matrix = build_frequency_matrix([p for _, _, p in kept], flagged)
    matrix = filter_by_min_count(matrix, config.min_count)
    stats["n_sense_pairs"] = int(len(matrix))
    if matrix.empty:
        raise ValueError(
            f"no sense pair exceeded min_count={config.min_count}; "
            "lower it or sample more words"
        )

    # Stage 5: normalization, then the dimension-sense mapping.
    normalized = _normalize_with_identifiers(matrix, config.normalization)

    if config.apply_variance_filter:
        from src.baselines.variance import variance_rank

        normalized = variance_rank(
            normalized, top_n=config.variance_top_n, skip_columns=2
        )

    peculiar = top_levels_by_column(
        normalized, config.top_threshold, config.tie_tolerance
    )

    mapping = mapping_from_peculiar_frame(
        peculiar,
        normalized,
        n_dims=model.n_dims,
        metadata={
            "embedding_model": model.name,
            "sense_strategy": senses.name,
            **config.as_dict(),
        },
    )
    stats["coverage"] = mapping.coverage
    stats["n_labelled_dims"] = len(mapping.covered_dims)

    return PipelineResult(
        mapping=mapping,
        peculiar=peculiar,
        normalized=normalized,
        frequency_matrix=matrix,
        stats=stats,
    )


def _normalize_with_identifiers(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    """Normalise, then put `level_0`/`level_1` back as the first two columns, joined on
    the row index (normalisation can drop all-zero rows).
    """
    normalized = rsca_mod.normalize(matrix, method=method)
    ids = matrix.index.to_frame(index=False)
    ids.columns = ["level_0", "level_1"]
    ids.index = matrix.index
    aligned = ids.loc[normalized.index]

    out = normalized.copy()
    out.insert(0, "level_1", aligned["level_1"].to_numpy())
    out.insert(0, "level_0", aligned["level_0"].to_numpy())
    return out.reset_index(drop=True)
