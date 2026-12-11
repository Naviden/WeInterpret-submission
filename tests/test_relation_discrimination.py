"""Held-out relation discrimination: AUC, dimension selection, discovery-only
scaling, the external corpus and its label budget, and the readiness checks.

Unit tests only: no driver, corpus download or model fetch.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import external_corpus as ec
from src.evaluation import relation_discrimination as rd
from src.runs import readiness
from src.statistics.plan import AnalysisPlan


# -- AUC -------------------------------------------------------------------


def test_auc_is_half_when_scores_are_indistinguishable():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert rd.auc(values, values) == pytest.approx(0.5)


def test_auc_is_one_when_positives_dominate():
    assert rd.auc(np.array([5.0, 6.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)
    assert rd.auc(np.array([1.0, 2.0]), np.array([5.0, 6.0])) == pytest.approx(0.0)


def test_auc_handles_ties_as_half_credit():
    assert rd.auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.5)


def test_auc_is_nan_without_both_classes():
    assert np.isnan(rd.auc(np.array([]), np.array([1.0])))


# -- deterministic, identical-count dimension selection --------------------


def test_selection_is_top_k_with_index_tie_break():
    scores = np.array([0.5, 0.9, 0.9, 0.1])
    assert rd.select_dimensions(scores, 2) == [1, 2]
    assert rd.select_dimensions(np.array([1.0, 1.0, 1.0]), 2) == [0, 1]


def test_every_method_selects_the_same_number_of_dimensions():
    n_dims, k = 64, rd.PRIMARY_DIMS_PER_RELATION
    rng = np.random.default_rng(0)
    for _ in range(5):
        assert len(rd.select_dimensions(rng.random(n_dims), k)) == k


def test_primary_setting_is_two_with_one_and_three_secondary():
    assert rd.PRIMARY_DIMS_PER_RELATION == 2
    assert set(rd.SECONDARY_DIMS_PER_RELATION) == {1, 3}


def test_matched_random_scores_are_deterministic_and_relation_specific():
    relations = [("a", "b"), ("c", "d")]
    first = rd.matched_random_scores(relations, 32, seed=7)
    second = rd.matched_random_scores(relations, 32, seed=7)
    for relation in relations:
        np.testing.assert_array_equal(first[relation], second[relation])
    assert not np.allclose(first[relations[0]], first[relations[1]])
    assert not np.allclose(
        first[relations[0]], rd.matched_random_scores(relations, 32, seed=8)[relations[0]]
    )


# -- discovery-only scale and pair scoring ---------------------------------


def test_scale_is_positive_and_sized_to_the_space():
    from src.embeddings.base import ArrayModel

    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(30)]
    model = ArrayModel({w: rng.normal(size=16) for w in words})
    pairs = [(words[i], words[i + 1]) for i in range(29)]
    scale = rd.discovery_scale(model, pairs, 16)
    assert scale.shape == (16,)
    assert (scale > 0).all(), "a zero scale would divide by zero"


def test_pair_scores_use_only_the_selected_dimensions():
    from src.embeddings.base import ArrayModel

    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(10)]
    model = ArrayModel({w: rng.normal(size=8) for w in words})
    pairs = [rd_pair(words[0], words[1])]
    scale = np.ones(8)
    a = rd.pair_scores(pairs, model, [0], scale)
    b = rd.pair_scores(pairs, model, [0, 1, 2], scale)
    assert a.shape == b.shape == (1,)
    assert a[0] != b[0], "widening the dimension set must change the score"


def rd_pair(w1, w2):
    from src.evaluation.relation_pairs import EvaluationPair

    return EvaluationPair(w1, w2, [w1, "mid", w2], 0.0, 0)


# -- external corpus: independence, pinning, coverage ----------------------


def test_lexicalization_is_deterministic_and_splits_multiword_lemmas():
    assert ec.lexicalize("domestic_dog|animal") == ["domestic", "dog", "animal"]
    assert ec.lexicalize("a|b") == [], "tokens shorter than 3 chars are dropped"
    assert ec.lexicalize("cat|cat") == ["cat"], "duplicates collapse deterministically"


def test_corpus_records_a_content_hash_and_independence_flag():
    corpus = ec.ExternalCorpus(
        name="toy",
        documents=[["alpha", "beta"], ["beta", "gamma"]],
        provenance={"corpus": "toy", "independent_of_wordnet": True,
                    "content_sha256": ec.content_hash([["alpha", "beta"]])},
    )
    described = corpus.describe()
    assert described["independent_of_wordnet"] is True
    assert len(described["content_sha256"]) == 64
    assert described["n_documents"] == 2


def test_content_hash_changes_with_content():
    assert ec.content_hash([["a"]]) != ec.content_hash([["b"]])


def test_coverage_reports_missing_labels_rather_than_dropping_them():
    corpus = ec.ExternalCorpus(name="toy", documents=[["dog", "animal"]])
    report = ec.coverage(["dog|animal", "quark|gluon", "xy|zw"], corpus)
    assert report["n_labels"] == 3
    assert report["n_observed"] == 1
    assert report["n_missing_from_corpus"] == 1
    assert report["n_unlexicalizable"] == 1, "labels with no usable token are counted"
    assert report["label_coverage"] == pytest.approx(1 / 3)


def test_npmi_is_none_for_unobserved_tokens():
    corpus = ec.ExternalCorpus(name="toy", documents=[["dog", "animal"]])
    assert corpus.npmi("dog", "absent") is None


# -- structural budget -----------------------------------------------------


def _mapping(labels, n_dims=32):
    from src.contracts import DimensionMapping

    return DimensionMapping(labels, n_dims, "m")


def test_budget_captures_all_four_margins():
    mapping = _mapping({0: [("a|b", 2.0), ("c|d", 1.0)], 5: [("a|b", 3.0)]})
    budget = ec.StructuralBudget.from_mapping(mapping)
    assert set(budget.dimensions) == {0, 5}
    assert budget.labels_per_dimension == {0: 2, 5: 1}
    assert budget.total_assignments == 3
    assert budget.label_multiset["a|b"] == 2


def test_assignment_respects_both_margins():
    mapping = _mapping({0: [("a|b", 2.0), ("c|d", 1.0)], 5: [("a|b", 3.0)],
                        9: [("e|f", 1.0)]})
    budget = ec.StructuralBudget.from_mapping(mapping)
    scores = {0: {"a|b": 5.0, "c|d": 4.0, "e|f": 0.1},
              5: {"a|b": 9.0, "c|d": 0.2, "e|f": 0.1},
              9: {"a|b": 0.1, "c|d": 0.1, "e|f": 7.0}}
    assignment = ec.assign_under_budget(scores, budget)
    assert {d: len(v) for d, v in assignment.items()} == budget.labels_per_dimension
    from collections import Counter

    used = Counter(label for labels in assignment.values() for label in labels)
    assert used == budget.label_multiset, "label frequencies must be preserved exactly"


def test_randomized_assignment_preserves_margins_but_ignores_scores():
    from collections import Counter

    mapping = _mapping({d: [("a|b", 1.0), ("c|d", 1.0)] for d in range(6)})
    budget = ec.StructuralBudget.from_mapping(mapping)
    scores = {d: {"a|b": 1.0, "c|d": 0.0} for d in range(6)}
    assignment = ec.assign_under_budget(scores, budget, randomize=True, seed=3)
    assert {d: len(v) for d, v in assignment.items()} == budget.labels_per_dimension
    used = Counter(label for labels in assignment.values() for label in labels)
    assert used == budget.label_multiset


def test_budget_mismatch_is_detected():
    a = ec.StructuralBudget.from_mapping(_mapping({0: [("a|b", 1.0)]}))
    b = ec.StructuralBudget.from_mapping(_mapping({0: [("a|b", 1.0), ("c|d", 1.0)]}))
    checks = a.matches(b)
    assert not checks["labels_per_dimension_matches"]
    assert not checks["total_assignments_matches"]


# -- stability -------------------------------------------------------------


def test_jaccard_overlap_of_dimension_sets():
    assert rd.jaccard([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert rd.jaccard([1, 2], [3, 4]) == pytest.approx(0.0)
    assert rd.jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)
    assert np.isnan(rd.jaccard([], []))


# -- readiness gates -------------------------------------------------------


def _cfg(**overrides):
    base = {
        "evidence_tier": "publication_evidence",
        "embedding_models": ["all-mpnet-base-v2"],
        "dataset": "wordnet-heldout-relations",
        "corpus": "20newsgroups",
        "primary_metric": "held_out_relation_auc",
        "statistical_unit": "relation",
        "top_level_replicate": "seed",
        "discovery_fraction": 0.6,
        "dims_per_relation": 2,
        "primary_methods": list(rd.PRIMARY_METHODS),
        "enforce_structural_budget": True,
        # Pair-level gates: >=10 pairs per class, balance within 0.10 SMD, and
        # >=10 eligible relations per model/seed.
        "min_pairs_per_class": 10,
        "max_pairs_per_class": 60,
        "max_abs_pair_smd": 0.10,
        "min_eligible_relations": 10,
        "corpus_content_sha256": "0" * 64,
        "stability": {"enabled": True, "top_k": 5},
        "replication": {"seeds": [0, 1, 2]},
        "statistics": {"correction": "holm", "bootstrap_resamples": 10000},
    }
    base.update(overrides)
    return base


def _check(cfg):
    return readiness.check(cfg, "method_comparison", AnalysisPlan.from_config(cfg))


def test_redesigned_config_is_ready():
    assert _check(_cfg()).ready




def test_coherence_cannot_be_the_primary_metric():
    result = _check(_cfg(primary_metric="npmi"))
    assert not result.ready
    assert "held_out_relation_auc" in " ".join(result.problems)


def test_missing_discovery_split_blocks():
    cfg = _cfg()
    cfg.pop("discovery_fraction")
    assert not _check(cfg).ready


def test_dimension_level_replication_blocks():
    assert not _check(_cfg(statistical_unit="dimension")).ready
    assert not _check(_cfg(top_level_replicate="relation")).ready








def test_non_primary_dims_per_relation_blocks():
    assert not _check(_cfg(dims_per_relation=3)).ready


def test_too_few_seeds_blocks():
    assert not _check(_cfg(replication={"seeds": [0]})).ready
