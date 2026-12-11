"""Relation-level reproducibility between two independent vocabulary samples.

Mapping stability asks: rerun WeInterpret on an independent sample from the same
vocabulary distribution, and does it recover the same relation-to-dimension
mapping? That is stability *within a fixed embedding coordinate system*, not
rotation invariance, and not a claim that any particular dimension index carries
a universal meaning. The comparison is `relation -> dimensions`.

Two quantities, kept apart because they answer different questions:

* **Retention** - of the relations either sample surfaces, how many does *both*
  surface? A method that recovers a relation only half the time is unstable
  however well it places the relations it does recover. Relations appearing in
  only one sample are counted and reported, never dropped silently.
* **Top-k dimension agreement** - among relations both samples recovered, do the
  two runs choose the same dimensions? Chance-corrected, because the Jaccard of
  two random k-subsets of a 768-dimensional space is near zero and an uncorrected
  0.30 would read as poor when it is in fact far above chance.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.evaluation import relation_discrimination as rd


def relation_dimensions(scores: Mapping[tuple, np.ndarray], relations: Iterable[tuple],
                        k: int) -> dict[tuple, tuple[int, ...]]:
    """relation -> its top-k dimensions, using Experiment 3's selection rule.

    Reuses `rd.select_dimensions` rather than reimplementing top-k, so the
    tie-breaking that Experiment 3 froze (ascending dimension index) is the same
    tie-breaking measured here.
    """
    out: dict[tuple, tuple[int, ...]] = {}
    for relation in relations:
        vector = scores.get(relation)
        if vector is None:
            continue
        out[relation] = tuple(rd.select_dimensions(vector, k))
    return out


def retention(relations_a: Iterable[tuple],
              relations_b: Iterable[tuple]) -> dict[str, Any]:
    """How often a relation surfaced by one sample is surfaced by the other.

    Every relation is accounted for: `n_only_a` and `n_only_b` are reported, not
    discarded. An analysis that silently restricts to the intersection is
    measuring agreement *conditional on retention*, which is a different and
    more flattering quantity.
    """
    a, b = {tuple(r) for r in relations_a}, {tuple(r) for r in relations_b}
    shared, union = a & b, a | b
    return {
        "n_relations_a": len(a),
        "n_relations_b": len(b),
        "n_shared": len(shared),
        "n_union": len(union),
        "n_only_a": len(a - b),
        "n_only_b": len(b - a),
        "n_dropped": len(union) - len(shared),
        # Symmetric: |A n B| / |A u B|. Insensitive to which sample is "first".
        "retention_rate": len(shared) / len(union) if union else float("nan"),
        # Asymmetric view, averaged: mean over the two directions of
        # P(recovered in the other | recovered in this one).
        "mean_conditional_retention": float(np.mean([
            len(shared) / len(a) if a else float("nan"),
            len(shared) / len(b) if b else float("nan"),
        ])) if a and b else float("nan"),
    }


def expected_jaccard(n_dims: int, k: int) -> float:
    """E[Jaccard] for two independent uniform k-subsets of `n_dims` dimensions.

    Exact rather than simulated: the overlap of two independent uniform
    k-subsets is hypergeometric, and Jaccard is i / (2k - i) for an overlap of
    i. Used to chance-correct agreement, and cross-checked against the empirical
    matched_random control - two independent routes to the same null.
    """
    from math import comb

    if k <= 0 or n_dims <= 0 or k > n_dims:
        return float("nan")
    total = comb(n_dims, k)
    value = 0.0
    for i in range(0, k + 1):
        ways = comb(k, i) * comb(n_dims - k, k - i)
        if ways == 0:
            continue
        value += (ways / total) * (i / (2 * k - i) if (2 * k - i) else 1.0)
    return float(value)


def dimension_agreement(dims_a: Mapping[tuple, Sequence[int]],
                        dims_b: Mapping[tuple, Sequence[int]],
                        *, n_dims: int, k: int) -> dict[str, Any]:
    """Top-k dimension agreement over the relations both samples recovered.

    `chance_corrected` is (observed - chance) / (1 - chance): 0 means
    indistinguishable from selecting k dimensions at random, 1 means identical
    selections. Reported alongside the raw value, never instead of it.
    """
    shared = sorted(set(dims_a) & set(dims_b))
    if not shared:
        return {
            "n_scored_relations": 0,
            "mean_jaccard": float("nan"),
            "exact_match_rate": float("nan"),
            "top1_agreement": float("nan"),
            "chance_jaccard": expected_jaccard(n_dims, k),
            "chance_corrected": float("nan"),
        }
    jaccards, exact, top1 = [], 0, 0
    for relation in shared:
        a, b = set(dims_a[relation]), set(dims_b[relation])
        union = a | b
        jaccards.append(len(a & b) / len(union) if union else 1.0)
        exact += a == b
        top1 += bool(dims_a[relation]) and bool(dims_b[relation]) and \
            dims_a[relation][0] == dims_b[relation][0]
    observed = float(np.mean(jaccards))
    chance = expected_jaccard(n_dims, k)
    return {
        "n_scored_relations": len(shared),
        "mean_jaccard": observed,
        "exact_match_rate": exact / len(shared),
        "top1_agreement": top1 / len(shared),
        "chance_jaccard": chance,
        "chance_corrected": (observed - chance) / (1 - chance) if chance < 1 else float("nan"),
    }


def replicate_report(scores_a, scores_b, relations_a, relations_b, *,
                     n_dims: int, k: int) -> dict[str, Any]:
    """One replicate's full report for one method: retention plus agreement.

    Both halves are returned together so a caller cannot record agreement while
    forgetting how many relations it was conditioned on.
    """
    dims_a = relation_dimensions(scores_a, relations_a, k)
    dims_b = relation_dimensions(scores_b, relations_b, k)
    report = retention(dims_a, dims_b)
    report.update(dimension_agreement(dims_a, dims_b, n_dims=n_dims, k=k))
    report["dims_per_relation"] = k
    return report


# -- evidence overlap ------------------------------------------------------
#
# Two samples drawn from one frame share words, and shared words produce shared
# supporting word pairs. A relation supported by the same pairs in both samples
# can agree on dimensions for a mechanical reason - the two runs partly saw the
# same evidence - rather than because the mapping is reproducible. Splitting
# agreement by whether the supporting pairs overlapped separates resampling
# consistency from out-of-sample stability.
#
# Descriptive and secondary: the strata are reported with their counts, and a
# small zero-overlap stratum is a fact to report, never a reason to change a
# threshold or abort.


def supporting_overlap(pairs_a: Iterable[tuple], pairs_b: Iterable[tuple]) -> dict[str, Any]:
    """Intersection, union and Jaccard of two relations' supporting pair sets."""
    a = {tuple(sorted(p)) for p in pairs_a}
    b = {tuple(sorted(p)) for p in pairs_b}
    union = a | b
    return {
        "n_support_a": len(a),
        "n_support_b": len(b),
        "n_support_intersection": len(a & b),
        "n_support_union": len(union),
        "support_jaccard": len(a & b) / len(union) if union else 0.0,
    }


def stratified_agreement(dims_a: Mapping[tuple, Sequence[int]],
                         dims_b: Mapping[tuple, Sequence[int]],
                         support_a: Mapping[tuple, Sequence[tuple]],
                         support_b: Mapping[tuple, Sequence[tuple]],
                         *, n_dims: int, k: int) -> dict[str, Any]:
    """Agreement split by whether the two samples shared any supporting pairs.

    Relations are aggregated **within this replicate** and the replicate is what
    later enters the across-replicate summary. Treating each relation as an
    independent observation would be the pseudoreplication this experiment was
    redesigned to avoid.
    """
    shared = sorted(set(dims_a) & set(dims_b))
    chance = expected_jaccard(n_dims, k)
    zero, nonzero, support_jaccards = [], [], []
    per_relation = []
    for relation in shared:
        overlap = supporting_overlap(support_a.get(relation, ()),
                                     support_b.get(relation, ()))
        support_jaccards.append(overlap["support_jaccard"])
        a, b = set(dims_a[relation]), set(dims_b[relation])
        union = a | b
        agreement = len(a & b) / len(union) if union else 1.0
        (zero if overlap["n_support_intersection"] == 0 else nonzero).append(agreement)
        per_relation.append({"relation": "|".join(relation),
                             "dimension_jaccard": agreement, **overlap})

    def corrected(values):
        if not values:
            return float("nan")
        return (float(np.mean(values)) - chance) / (1 - chance) if chance < 1 \
            else float("nan")

    return {
        "n_shared_relations": len(shared),
        "n_zero_support_overlap": len(zero),
        "n_nonzero_support_overlap": len(nonzero),
        "agreement_zero_support_overlap": float(np.mean(zero)) if zero else float("nan"),
        "agreement_nonzero_support_overlap":
            float(np.mean(nonzero)) if nonzero else float("nan"),
        "chance_corrected_zero_support_overlap": corrected(zero),
        "chance_corrected_nonzero_support_overlap": corrected(nonzero),
        "mean_support_jaccard":
            float(np.mean(support_jaccards)) if support_jaccards else float("nan"),
        "total_support_intersection":
            float(sum(r["n_support_intersection"] for r in per_relation)),
        "total_support_union":
            float(sum(r["n_support_union"] for r in per_relation)),
        "per_relation": per_relation,
    }


# -- matched-random stability control --------------------------------------

MATCHED_RANDOM_CONTROL_VERSION = "side_aware_v2"

# `rd.matched_random_scores` seeds each relation with sha256(("matched_random",
# seed, *relation)), the intended null when a score matrix is used once. A
# stability replicate draws twice and compares the draws; with the same seed and
# relation both sides would receive an identical vector, so the stability
# control below also seeds on the sample side.
INVALID_V1_REASON = (
    "matched_random without the sample side in its seed gives both samples "
    "identical draws (agreement 1.0 by construction); it is not a stability control."
)


def matched_random_stability_scores(relations, n_dims: int, *, model: str,
                                    replicate: int, side: str,
                                    sample_hash: str | None = None,
                                    version: str = MATCHED_RANDOM_CONTROL_VERSION):
    """Independent but deterministic random scores for one side of a replicate.

    The seed carries model, replicate, side, relation and control version, so the
    two sides of a replicate draw independently while any rerun reproduces both
    exactly. `sample_hash` may be supplied instead of relying on the side label
    alone; it is folded in when present.
    """
    if side not in ("A", "B"):
        raise ValueError(f"side must be 'A' or 'B', got {side!r}")
    out = {}
    for relation in sorted(relations):
        digest = hashlib.sha256("\x1f".join([
            "matched_random", version, str(model), str(replicate), side,
            sample_hash or "", *relation,
        ]).encode()).hexdigest()
        out[tuple(relation)] = np.random.default_rng(
            int(digest[:16], 16)).random(n_dims)
    return out
