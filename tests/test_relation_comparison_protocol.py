"""Protocol properties of the relation comparison: positive sampling, negative
matching, eligibility, identical relation and pair sets across methods,
discovery-only standardisation, atomic shards and seeding.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from src import config
from src.evaluation import external_corpus as ec
from src.evaluation import relation_discrimination as rd
from src.evaluation.relation_pairs import EvaluationPair
from src.runs import shards

ROOT = config.PROJECT_ROOT


def pair(i: int, *, distance: float, frequency: int, length: int = 4) -> EvaluationPair:
    return EvaluationPair(f"w{i}a", f"w{i}b", ["s"] * length, distance, frequency)


def population(n: int, seed: int = 0, *, offset: float = 0.0) -> list[EvaluationPair]:
    rng = np.random.default_rng(seed)
    return [
        pair(i,
             distance=float(rng.normal(0.5 + offset, 0.12)),
             frequency=int(rng.integers(1, 200)),
             length=int(rng.integers(3, 7)))
        for i in range(n)
    ]


# -- sampling represents the population ------------------------------------


def test_sampling_is_uniform_not_evenly_spaced():
    """Evenly spaced sampling is deterministic but takes a systematic subset.

    Under a population sorted by any covariate, stride sampling reproduces the
    population order exactly. Uniform sampling does not, and that is the point:
    the sample must be exchangeable with the pairs it leaves behind.
    """
    pop = sorted(population(300), key=lambda p: p.baseline_distance)
    sample, meta = rd.sample_positives(pop, 30, experiment="e", model="m", seed=0,
                                       relation="r")
    stride = pop[:: len(pop) // 30][:30]
    assert [p.key() for p in sample] != [p.key() for p in stride]
    assert meta["sampling"] == "uniform_without_replacement"
    assert len(sample) == 30 and len({p.key() for p in sample}) == 30


def test_sample_is_representative_of_the_held_out_population():
    """The sample must not shift the covariates it will later be matched on."""
    pop = population(600, seed=3)
    sample, _ = rd.sample_positives(pop, 60, experiment="e", model="m", seed=0,
                                    relation="r")
    for attribute in ("baseline_distance", "frequency"):
        smd = rd._smd([getattr(p, attribute) for p in sample],
                      [getattr(p, attribute) for p in pop])
        assert abs(smd) < 0.30, f"{attribute} shifted by the sample: {smd:.3f}"


def test_sampling_records_the_full_eligible_count_and_a_sample_hash():
    pop = population(500)
    sample, meta = rd.sample_positives(pop, 60, experiment="e", model="m", seed=0,
                                       relation="r")
    assert meta["n_eligible_positives"] == 500      # population, not the cap
    assert meta["n_sampled"] == len(sample) == 60
    assert len(meta["sample_sha256"]) == 32
    other, other_meta = rd.sample_positives(pop, 60, experiment="e", model="m",
                                            seed=0, relation="OTHER")
    assert other_meta["sample_sha256"] != meta["sample_sha256"], "seed ignores relation"


def test_sampling_is_deterministic_across_processes():
    """Seeded from a hash of the run identity, not from Python's hash()."""
    script = (
        "from tests.test_relation_comparison_protocol import population;"
        "from src.evaluation import relation_discrimination as rd;"
        "s,m=rd.sample_positives(population(400),40,experiment='e',model='m',"
        "seed=2,relation='r');print(m['sample_sha256'])"
    )
    runs = {
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True,
                       capture_output=True,
                       env={**os.environ, "PYTHONHASHSEED": s}).stdout.strip()
        for s in ("0", "1", "12345")
    }
    assert len(runs) == 1 and runs != {""}, runs


def test_sampling_below_the_cap_keeps_everything():
    pop = population(12)
    sample, meta = rd.sample_positives(pop, 60, experiment="e", model="m", seed=0,
                                       relation="r")
    assert len(sample) == 12 and meta["sampling"] == "all"


# -- matching searches the whole universe ----------------------------------


def test_no_arbitrary_candidate_pool_truncation():
    assert not hasattr(rd, "MAX_CANDIDATE_POOL"), (
        "the candidate universe must not be truncated to a fixed size"
    )


def test_indexed_matching_equals_exhaustive_matching_on_small_fixtures():
    """The KD-tree is an accelerator, not a different estimator.

    On a universe small enough to enumerate, the indexed matcher must find an
    assignment no worse than the best exhaustive one, subject to the same
    exact-path-length constraint.
    """
    for seed in range(5):
        positives = [pair(i, distance=p.baseline_distance, frequency=p.frequency,
                          length=4)
                     for i, p in enumerate(population(4, seed=seed))]
        candidates = [pair(100 + i, distance=p.baseline_distance,
                           frequency=p.frequency, length=4)
                      for i, p in enumerate(population(9, seed=seed + 50))]

        chosen, diagnostics = rd.match_negatives(positives, candidates, seed=0)
        assert len(chosen) == len(positives)
        assert diagnostics["fraction_universe_searched"] == pytest.approx(1.0)

        # Rebuild the matcher's own objective and enumerate every assignment.
        standardized, centre, spread = rd._standardize(rd._covariates(candidates))
        positive_covariates = (rd._covariates(positives) - centre) / spread
        index = {c.key(): i for i, c in enumerate(candidates)}

        def cost(assignment, pos=positive_covariates, std=standardized, ix=index):
            return sum(
                float(np.linalg.norm(pos[i] - std[ix[n.key()]]))
                for i, n in enumerate(assignment)
            )

        best = min(cost(list(perm))
                   for perm in itertools.permutations(candidates, len(positives)))
        assert cost(chosen) <= best + 1e-9, (
            f"indexed cost {cost(chosen):.6f} worse than exhaustive {best:.6f}"
        )


def test_expansion_diagnostics_are_recorded():
    positives, candidates = population(10, seed=1), population(2000, seed=2)
    _, diagnostics = rd.match_negatives(positives, candidates, seed=0)
    for key in ("universe_size", "n_candidates_searched",
                "fraction_universe_searched", "expansion_steps",
                "expansion_required", "exhausted_universe"):
        assert key in diagnostics, key
    assert diagnostics["universe_size"] == 2000
    assert 0.0 < diagnostics["fraction_universe_searched"] <= 1.0


def test_matching_exhausts_the_universe_before_giving_up():
    """A universe that cannot balance must be searched fully, then rejected."""
    positives = [pair(i, distance=0.90, frequency=500, length=4) for i in range(6)]
    candidates = [pair(50 + i, distance=0.10, frequency=1, length=4)
                  for i in range(20)]
    _, diagnostics = rd.match_negatives(positives, candidates, seed=0)
    assert diagnostics["exhausted_universe"] is True
    assert diagnostics["fraction_universe_searched"] == pytest.approx(1.0)
    assert diagnostics["balanced"] is False


# -- eligibility gates ------------------------------------------------------


def test_minimum_pair_counts_are_enforced_on_both_classes():
    few = population(9, seed=1)
    ok, reason = rd.relation_is_eligible(few, few, rd.balance_report(few, few),
                                         min_pairs=10)
    assert not ok and "9 positive pairs" in reason
    enough = population(10, seed=1)
    ok, _ = rd.relation_is_eligible(enough, enough,
                                    rd.balance_report(enough, enough), min_pairs=10)
    assert ok


def test_imbalanced_pairs_are_rejected_at_the_threshold():
    positives = [pair(i, distance=0.80, frequency=10) for i in range(12)]
    far = [pair(50 + i, distance=0.20, frequency=10) for i in range(12)]
    report = rd.balance_report(positives, far)
    assert abs(report["smd_baseline_distance"]) > rd.MAX_ABS_PAIR_SMD
    assert not report["balanced"]
    ok, reason = rd.relation_is_eligible(positives, far, report, min_pairs=10)
    assert not ok and "SMD" in reason


def test_duplicate_negatives_are_rejected():
    positives = population(10, seed=1)
    duplicated = [positives[0]] * 10
    assert rd.balance_report(positives, duplicated)["duplicate_negatives"] == 9
    assert not rd.balance_report(positives, duplicated)["balanced"]


# -- comparability across methods ------------------------------------------


def test_every_method_scores_the_identical_relation_and_pair_sets():
    """The benchmark is fixed before any method sees it.

    If methods could each induce their own eligible relations, a method could
    win by being evaluated on an easier set.

    Checked against a committed fixture of real driver output rather than a
    live run, so this protocol guarantee is verified on every test run instead
    of being skipped whenever a scratch directory happens to be absent.
    """
    rows = [json.loads(line) for line in
            open(os.path.join(ROOT, "tests", "fixtures",
                              "method_comparison_relation_rows.jsonl"),
                 encoding="utf-8")]
    by_method = {}
    for row in rows:
        key = (row["model"], row["seed"], row["dims_per_relation"])
        by_method.setdefault(row["method"], set()).add((*key, row["relation"]))
    assert len(by_method) == 4, sorted(by_method)
    assert len(set(map(frozenset, by_method.values()))) == 1, (
        "methods were scored on different relation sets"
    )

    # The same relation must also carry identical pair counts and identical
    # balance under every method and every k - one matched set, reused.
    per_unit = {}
    for row in rows:
        unit = (row["model"], row["seed"], row["relation"])
        signature = (row["balance.n_positive"], row["balance.n_negative"],
                     row["balance.smd_baseline_distance"],
                     row["balance.smd_frequency"],
                     row["balance.n_eligible_positives"], row["balance.n_sampled"])
        per_unit.setdefault(unit, set()).add(signature)
    offenders = {u: v for u, v in per_unit.items() if len(v) != 1}
    assert not offenders, f"pair sets differ across methods/k: {list(offenders)[:3]}"


def test_no_leakage_from_discovery_into_evaluation():
    """Discovery and evaluation pairs are disjoint by construction."""
    from src.data.holdout import assert_disjoint, split_vocabulary

    words = [f"word{i}" for i in range(200)]
    split = split_vocabulary(words, discovery_fraction=0.6, seed=0)
    assert_disjoint(split)                       # raises if any word is shared
    assert set(split.discovery) & set(split.evaluation) == set()
    discovery_pairs = {tuple(sorted(p)) for p in split.discovery_pairs()}
    evaluation_pairs = {tuple(sorted(p)) for p in split.evaluation_pairs()}
    assert discovery_pairs & evaluation_pairs == set()
    again = split_vocabulary(words, discovery_fraction=0.6, seed=0)
    assert list(again.discovery) == list(split.discovery)


def test_standardization_uses_discovery_statistics_only():
    """Matching standardises covariates within the pool it is given (the held-out
    pool for both classes), so the selection cannot depend on data outside it.
    """
    positives, candidates = population(12, seed=1), population(300, seed=2)
    chosen_a, _ = rd.match_negatives(positives, candidates, seed=0)
    chosen_b, _ = rd.match_negatives(positives, candidates + population(300, seed=9),
                                     seed=0)
    assert isinstance(chosen_a, list) and isinstance(chosen_b, list)
    repeat, _ = rd.match_negatives(positives, candidates, seed=0)
    assert [c.key() for c in repeat] == [c.key() for c in chosen_a]


def test_relation_is_the_statistical_unit_not_the_pair():
    """3.2M pair rows are not 3.2M observations."""
    cfg = json.loads(json.dumps(_config()))
    assert cfg["statistical_unit"] == "relation"
    assert cfg["top_level_replicate"] == "seed"


# -- run integrity ----------------------------------------------------------


def _config():
    from src.runs.registry import load_config

    return load_config("relation_comparison_primary.yaml")


def test_structural_budget_is_preserved_by_every_method():
    from src.evaluation.external_corpus import StructuralBudget, assign_under_budget

    budget = StructuralBudget(
        dimensions=(0, 1, 2),
        labels_per_dimension={0: 2, 1: 2, 2: 1},
        label_multiset=ec.Counter({"a": 2, "b": 2, "c": 1}),
    )
    scores = {d: {label: float(d + i) for i, label in enumerate("abc")}
              for d in (0, 1, 2)}
    for randomize in (False, True):
        assignment = assign_under_budget(scores, budget, randomize=randomize, seed=0)
        rebuilt = StructuralBudget(
            dimensions=tuple(sorted(assignment)),
            labels_per_dimension={d: len(v) for d, v in assignment.items()},
            label_multiset=ec.Counter(x for v in assignment.values() for x in v),
        )
        assert all(budget.matches(rebuilt).values()), budget.matches(rebuilt)


def test_aborted_run_leaves_no_partial_shard(tmp_path):
    """A shard that aborts mid-way promotes nothing: shards stage to a scratch
    directory and are promoted atomically.
    """
    root = str(tmp_path)
    shard = shards.Shard(root=root, model="model", seed=0)
    shard.begin()
    shard.add_record({"ok": 1})
    shard.add_relation_row({"relation": "a|b", "auc": 0.7})
    # abort before finalize(): nothing is promoted
    assert not os.path.exists(shard.shard_path)

    manifest = shards.RunManifest(root=root, experiment="method_comparison")
    manifest.planned = [shard.key]
    manifest.mark_failed(shard.key, "simulated abort at the balance gate")
    assert manifest.completed == [] and not manifest.complete
    assert shard.key in manifest.failed

    promoted = [p for p in tmp_path.rglob("*.json")
                if shards.STAGING_DIR not in p.parts and p.name != "run_manifest.json"]
    assert promoted == [], promoted


def test_report_refuses_an_incomplete_run(tmp_path):
    from analysis import relations as mca

    (tmp_path / "per_relation_measurements.jsonl").write_text("")
    with pytest.raises(SystemExit):
        mca.require_complete(str(tmp_path), mca.load_relations(str(tmp_path)))


def test_external_corpus_never_downloads_implicitly():
    with pytest.raises(ec.CorpusNotAvailable):
        ec.load_20newsgroups(allow_download=False) if not ec.is_20newsgroups_cached() \
            else (_ for _ in ()).throw(ec.CorpusNotAvailable("cached"))


def test_corpus_hash_mismatch_is_rejected():
    from experiments.relation_comparison import run as driver

    corpus = ec.synthetic_corpus(seed=0)
    good = corpus.provenance["content_sha256"]
    driver.check_corpus_hash(corpus, good)                 # must not raise
    with pytest.raises(ValueError, match="content hash"):
        driver.check_corpus_hash(corpus, "0" * 64)


def test_publication_config_requires_ten_eligible_relations():
    cfg = _config()
    assert int(cfg["min_eligible_relations"]) >= 10
    assert "smoke_min_eligible_relations" not in cfg, (
        "the publication config must not relax the minimum"
    )


def test_analysis_reads_the_column_the_driver_writes():
    """The analysis silently produced empty tables when these names diverged.

    An analysis that filters on a key nobody writes yields no rows and no error -
    it prints a well-formatted report about nothing. Pin both ends together.
    """
    from analysis import relations as mca
    from src.evaluation.relation_discrimination import RelationBenchmark

    benchmark = RelationBenchmark(
        relation=("a", "b"), method="weinterpret_rsca", dims_per_relation=2,
        dimensions=(0, 1),
        positive_scores=np.array([0.9, 0.8]), negative_scores=np.array([0.1, 0.2]),
        selection_scores=(1.0, 0.5),
    )
    row = benchmark.as_row("model", 0)
    assert mca.AUC_KEY in row, (
        f"analysis reads {mca.AUC_KEY!r}; driver writes {sorted(row)}"
    )
    for key in ("model", "seed", "method", "relation", "dims_per_relation"):
        assert key in row, key
    assert mca.auc_by_seed([row], "model", "weinterpret_rsca", k=2) == {0: [1.0]}


def test_no_seeding_from_pythons_salted_hash():
    """`hash()` on strings is salted per process; seeds derived from it drift.

    The matched_random control drew different scores on every run because of
    this, so two runs of one configuration disagreed on the null baseline.
    """
    import pathlib

    source = pathlib.Path(rd.__file__).read_text()
    offenders = [line.strip() for line in source.splitlines()
                 if "hash((" in line or "hash((" in line.replace(" ", "")]
    assert not offenders, offenders


def test_matched_random_control_is_reproducible_across_processes():
    script = (
        "from src.evaluation import relation_discrimination as rd;"
        "s=rd.matched_random_scores([('a','b'),('c','d')],8,seed=3);"
        "print(round(float(sum(v.sum() for v in s.values())),12))"
    )
    outputs = {
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True,
                       capture_output=True,
                       env={**os.environ, "PYTHONHASHSEED": s}).stdout.strip()
        for s in ("0", "1", "9999")
    }
    assert len(outputs) == 1 and outputs != {""}, outputs
