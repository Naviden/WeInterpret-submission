"""Held-out relation discrimination (Section 5.2).

On relations whose evaluation pairs were not used to build any mapping, do the
dimensions a method selects discriminate pairs whose WordNet path contains the
relation from matched pairs whose path does not?

Every method produces a score matrix score[relation][dimension] from discovery
data only; methods differ only in how that matrix is computed. All methods are
scored on the same relations, held-out pairs, number of selected dimensions and
scoring rule.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

# Primary number of dimensions per relation; 1 and 3 are secondary readouts.
PRIMARY_DIMS_PER_RELATION = 2
SECONDARY_DIMS_PER_RELATION = (1, 3)

PRIMARY_METHODS = (
    "weinterpret_rsca",
    "frequency_only",
    "mean_difference",
    "matched_random",
)


# -- score matrices --------------------------------------------------------
#
# Each builder returns {relation: array of shape (n_dims,)}, higher = the method
# considers that dimension more associated with that relation. All are computed
# from discovery words and discovery pairs only.


def weinterpret_rsca_scores(normalized, relations, n_dims) -> dict:
    """The existing RSCA score, read off the normalized frequency matrix.

    `normalized` carries `level_0`/`level_1` identifier columns plus one column
    per 1-indexed dimension.
    """
    numeric = normalized.drop(columns=["level_0", "level_1"], errors="ignore")
    lookup = {}
    for position, (a, b) in enumerate(
        zip(normalized["level_0"], normalized["level_1"])
    ):
        lookup[(a, b)] = numeric.iloc[position]

    out = {}
    for relation in relations:
        row = lookup.get(relation)
        if row is None:
            continue
        scores = np.zeros(n_dims, dtype=float)
        for column in numeric.columns:
            dim = int(column) - 1              # matrix columns are 1-indexed
            if 0 <= dim < n_dims:
                value = float(row[column])
                scores[dim] = value if np.isfinite(value) else 0.0
        out[relation] = scores
    return out


def frequency_only_scores(frequency_matrix, relations, n_dims) -> dict:
    """Raw dimension-relation co-occurrence counts, *before* RSCA.

    Identical inputs to WeInterpret, without normalisation for how active a
    relation or a dimension is overall.
    """
    out = {}
    index = {tuple(sorted(key)): key for key in frequency_matrix.index}
    for relation in relations:
        key = index.get(tuple(sorted(relation)))
        if key is None:
            continue
        row = frequency_matrix.loc[key]
        scores = np.zeros(n_dims, dtype=float)
        for column in frequency_matrix.columns:
            dim = int(column) - 1
            if 0 <= dim < n_dims:
                scores[dim] = float(row[column])
        out[relation] = scores
    return out


def mean_difference_scores(
    relation_pairs, model, relations, n_dims
) -> dict:
    """Discovery-only mean |coordinate difference| over pairs carrying a relation.

    How much each coordinate moves, on average, for discovery pairs whose WordNet
    path contains the relation.
    """
    out = {}
    for relation in relations:
        pairs = relation_pairs.get(relation, [])
        if not pairs:
            continue
        left = model.encode([a for a, _ in pairs])
        right = model.encode([b for _, b in pairs])
        usable = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
        if not usable.any():
            continue
        differences = np.abs(left[usable] - right[usable])
        scores = differences.mean(axis=0)
        out[relation] = scores[:n_dims] if scores.size >= n_dims else np.pad(
            scores, (0, n_dims - scores.size)
        )
    return out


def matched_random_scores(relations, n_dims, seed) -> dict:
    """Deterministic random scores - the null control for dimension selection.

    Seeded per relation from a SHA-256 digest of (seed, relation), so the draw is
    reproducible across processes and independent across relations.
    """
    out = {}
    for relation in sorted(relations):
        digest = hashlib.sha256(
            "\x1f".join(["matched_random", str(seed), *relation]).encode()
        ).hexdigest()
        out[relation] = np.random.default_rng(int(digest[:16], 16)).random(n_dims)
    return out


# -- dimension selection ---------------------------------------------------


def select_dimensions(scores: np.ndarray, k: int) -> list[int]:
    """Top-k dimensions by score, ties broken by ascending index.

    Deterministic: two methods with identical score vectors select identically.
    """
    order = sorted(range(len(scores)), key=lambda d: (-float(scores[d]), d))
    return sorted(order[:k])


# -- held-out scoring ------------------------------------------------------


def discovery_scale(model, discovery_pairs, n_dims, max_pairs=4000, seed=0) -> np.ndarray:
    """Per-dimension scale of |coordinate difference|, from discovery pairs only.

    Standardising by a discovery-derived scale keeps evaluation data out of the
    scoring rule and stops high-variance coordinates from dominating the mean.
    """
    pairs = list(discovery_pairs)
    if len(pairs) > max_pairs:
        picks = np.random.default_rng(seed).choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in sorted(picks)]
    left = model.encode([a for a, _ in pairs])
    right = model.encode([b for _, b in pairs])
    usable = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
    differences = np.abs(left[usable] - right[usable])
    scale = differences.std(axis=0)
    # zero or non-finite scales are replaced by 1.0 (the coordinate is left unstandardised)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return scale[:n_dims]


def pair_scores(pairs, model, dims: Sequence[int], scale: np.ndarray) -> np.ndarray:
    """Mean standardized |coordinate difference| over the selected dimensions."""
    if not pairs or not len(dims):
        return np.array([])
    left = model.encode([p.word1 for p in pairs])
    right = model.encode([p.word2 for p in pairs])
    index = np.asarray(list(dims), dtype=int)
    differences = np.abs(left[:, index] - right[:, index]) / scale[index]
    return differences.mean(axis=1)


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Rank-based AUC. 0.5 = no discrimination.

    Computed from the Mann-Whitney U statistic; ties contribute 0.5.
    """
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    combined = np.concatenate([positive, negative])
    ranks = combined.argsort().argsort().astype(float) + 1.0
    # average ranks over ties
    order = np.argsort(combined)
    sorted_values = combined[order]
    start = 0
    for i in range(1, len(sorted_values) + 1):
        if i == len(sorted_values) or sorted_values[i] != sorted_values[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    rank_sum = ranks[: positive.size].sum()
    u = rank_sum - positive.size * (positive.size + 1) / 2
    return float(u / (positive.size * negative.size))


@dataclass
class RelationBenchmark:
    """One (relation, method, dims_per_relation) held-out measurement."""

    relation: tuple[str, str]
    method: str
    dims_per_relation: int
    dimensions: tuple[int, ...]
    positive_scores: np.ndarray
    negative_scores: np.ndarray
    selection_scores: tuple[float, ...] = ()
    runtime_seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def auc(self) -> float:
        return auc(self.positive_scores, self.negative_scores)

    @property
    def score_difference(self) -> float:
        """Target minus matched-unrelated mean score."""
        if self.positive_scores.size == 0 or self.negative_scores.size == 0:
            return float("nan")
        return float(self.positive_scores.mean() - self.negative_scores.mean())

    def as_row(self, model: str, seed: int) -> dict[str, Any]:
        return {
            "model": model,
            "seed": seed,
            "relation": "|".join(self.relation),
            "method": self.method,
            "dims_per_relation": self.dims_per_relation,
            "dimensions": list(self.dimensions),
            "selection_scores": [float(s) for s in self.selection_scores],
            "held_out_relation_auc": self.auc,
            "score_difference": self.score_difference,
            "n_positive_pairs": int(self.positive_scores.size),
            "n_negative_pairs": int(self.negative_scores.size),
            "positive_mean": float(self.positive_scores.mean())
            if self.positive_scores.size else float("nan"),
            "negative_mean": float(self.negative_scores.mean())
            if self.negative_scores.size else float("nan"),
            "runtime_seconds": self.runtime_seconds,
            **self.extra,
        }


def jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    union = sa | sb
    return len(sa & sb) / len(union) if union else float("nan")


# -- eligibility: pair availability and balance ---------------------------
#
# Eligibility is decided before any method is scored.

MIN_PAIRS_PER_CLASS = 10          # positives and negatives, each
MAX_ABS_PAIR_SMD = 0.10           # baseline cosine distance and frequency proxy

def _smd(a: Sequence[float], b: Sequence[float]) -> float:
    """Pooled-SD standardized mean difference; 0.0 when both sides are constant."""
    x, y = np.asarray(list(a), float), np.asarray(list(b), float)
    if x.size < 2 or y.size < 2:
        return 0.0 if x.size and y.size and x.mean() == y.mean() else float("inf")
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2.0)
    if pooled == 0:
        return 0.0 if x.mean() == y.mean() else float("inf")
    return float((x.mean() - y.mean()) / pooled)


def balance_report(positives, negatives) -> dict[str, Any]:
    """Balance of a positive/negative set on every matched covariate."""
    distance = _smd([p.baseline_distance for p in positives],
                    [n.baseline_distance for n in negatives])
    frequency = _smd([p.frequency for p in positives],
                     [n.frequency for n in negatives])
    lengths_equal = sum(
        1 for p, n in zip(positives, negatives) if p.path_length == n.path_length
    )
    keys = [n.key() for n in negatives]
    return {
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "counts_equal": len(positives) == len(negatives),
        "smd_baseline_distance": distance,
        "smd_frequency": frequency,
        "exact_path_length_fraction": lengths_equal / len(positives) if positives else 0.0,
        "duplicate_negatives": len(keys) - len(set(keys)),
        "balanced": (
            len(positives) == len(negatives)
            and abs(distance) <= MAX_ABS_PAIR_SMD
            and abs(frequency) <= MAX_ABS_PAIR_SMD
            and len(keys) == len(set(keys))
        ),
    }


# At most 60 positives (and 60 matched negatives) per relation; relations with
# 10-60 positives use all of them.
MAX_PAIRS_PER_CLASS = 60

# Neighbour retrieval widths, widened until balance holds or every candidate has been searched.
EXPANSION_SCHEDULE = (8, 20, 50, 120, 300, 800, None)   # None = entire universe


def sample_positives(positives, limit, *, experiment, model, seed, relation):
    """Uniform sample without replacement, deterministically seeded.

    The seed is derived from (experiment, model, split seed, relation), so the
    sample is reproducible and independent across relations.
    """
    total = len(positives)
    if total <= limit:
        return list(positives), {
            "n_eligible_positives": total, "n_sampled": total,
            "sampling": "all", "sampling_seed": None,
            "sample_sha256": _sample_hash(positives),
        }
    key = hashlib.sha256(
        "\x1f".join([experiment, str(model), str(seed), "|".join(relation)]).encode()
    ).hexdigest()
    stream = np.random.default_rng(int(key[:16], 16))
    picks = sorted(stream.choice(total, size=limit, replace=False).tolist())
    sampled = [positives[i] for i in picks]
    return sampled, {
        "n_eligible_positives": total, "n_sampled": len(sampled),
        "sampling": "uniform_without_replacement",
        "sampling_seed": key[:16],
        "sample_sha256": _sample_hash(sampled),
    }


def _sample_hash(pairs) -> str:
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update(f"{pair.word1}\x1f{pair.word2}\x1e".encode())
    return digest.hexdigest()[:32]


# -- indexed negative matching over the FULL candidate universe -----------


def _covariates(pairs) -> np.ndarray:
    """(n, 2) matrix of the two continuous matching variables."""
    return np.array([[p.baseline_distance, float(p.frequency)] for p in pairs], float)


def _standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centre = matrix.mean(axis=0)
    spread = matrix.std(axis=0)
    spread[spread <= 0] = 1.0
    return (matrix - centre) / spread, centre, spread


def match_negatives(positives, candidates, *, seed=0,
                    max_abs_smd=MAX_ABS_PAIR_SMD) -> tuple[list, dict]:
    """One matched negative per positive, over the entire candidate universe.

    No candidate is excluded a priori. Efficiency comes from indexing, not from
    truncating the population:

    1. Candidates are partitioned by path length (the exact-match variable).
    2. Within a partition, a KD-tree indexes the standardized (baseline cosine
       distance, frequency proxy) plane.
    3. Each positive retrieves its nearest candidates; the union is solved as one
       one-to-one assignment, so no candidate serves two positives.
    4. If aggregate balance fails, the retrieval width expands deterministically
       and the assignment is re-solved - ending, if necessary, with the complete
       universe.

    Matching never sees a method score, a selected dimension, or an evaluation
    outcome.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree

    if not positives or not candidates:
        return [], {"reason": "no pairs", "universe_size": len(candidates)}

    buckets: dict[int, list[int]] = {}
    for i, candidate in enumerate(candidates):
        buckets.setdefault(candidate.path_length, []).append(i)

    all_covariates = _covariates(candidates)
    standardized, centre, spread = _standardize(all_covariates)
    trees = {
        length: cKDTree(standardized[np.array(idx)])
        for length, idx in buckets.items() if idx
    }
    positive_covariates = (_covariates(positives) - centre) / spread

    universe = len(candidates)
    for expansion, width in enumerate(EXPANSION_SCHEDULE):
        pool: set[int] = set()
        for position, positive in enumerate(positives):
            idx = buckets.get(positive.path_length)
            if not idx:                      # no exact path-length match available
                idx = list(range(universe))
                pool.update(idx if width is None else idx[:width])
                continue
            if width is None:
                pool.update(idx)
                continue
            tree = trees[positive.path_length]
            k = min(width, len(idx))
            _, neighbours = tree.query(positive_covariates[position], k=k)
            neighbours = np.atleast_1d(neighbours)
            pool.update(int(idx[int(n)]) for n in neighbours if n < len(idx))

        pool_list = sorted(pool)
        if len(pool_list) < len(positives):
            continue
        cost = np.linalg.norm(
            positive_covariates[:, None, :] - standardized[pool_list][None, :, :],
            axis=-1,
        )
        rows, cols = linear_sum_assignment(cost)
        chosen = [candidates[pool_list[int(c)]] for c in cols[np.argsort(rows)]]
        report = balance_report(positives, chosen)
        if report["balanced"] or width is None:
            return chosen, {
                **report,
                "universe_size": universe,
                "n_candidates_searched": len(pool_list),
                "fraction_universe_searched": len(pool_list) / universe,
                "expansion_steps": expansion,
                "expansion_required": expansion > 0,
                "exhausted_universe": width is None,
            }
    return [], {"reason": "no feasible assignment", "universe_size": universe}


def relation_is_eligible(positives, negatives, report,
                         min_pairs=MIN_PAIRS_PER_CLASS) -> tuple[bool, str]:
    """Eligibility decided before any method runs."""
    if len(positives) < min_pairs:
        return False, f"only {len(positives)} positive pairs (need {min_pairs})"
    if len(negatives) < min_pairs:
        return False, f"only {len(negatives)} negative pairs (need {min_pairs})"
    if not report["counts_equal"]:
        return False, "positive and negative counts differ"
    if report["duplicate_negatives"]:
        return False, f"{report['duplicate_negatives']} duplicate negative pairs"
    if abs(report["smd_baseline_distance"]) > MAX_ABS_PAIR_SMD:
        return False, (f"|SMD| baseline distance {report['smd_baseline_distance']:.4f} "
                       f"> {MAX_ABS_PAIR_SMD}")
    if abs(report["smd_frequency"]) > MAX_ABS_PAIR_SMD:
        return False, (f"|SMD| frequency {report['smd_frequency']:.4f} "
                       f"> {MAX_ABS_PAIR_SMD}")
    return True, "eligible"


def index_pairs_by_relation(pairs) -> dict:
    """relation -> list of pair indices whose path contains it.

    Built in a single pass over the evaluation pairs.
    """
    index: dict[tuple[str, str], list[int]] = {}
    for position, pair in enumerate(pairs):
        path = pair.path
        for i in range(len(path) - 1):
            key = tuple(sorted((path[i], path[i + 1])))
            index.setdefault(key, []).append(position)
    return {key: sorted(set(v)) for key, v in index.items()}
