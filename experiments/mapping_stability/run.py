"""Experiment 4: mapping stability across independent vocabulary samples.

Research question
-----------------
When WeInterpret is rerun on an independent sample from the same vocabulary
distribution, does it recover a similar relation-to-dimension mapping?

This is stability **within a fixed embedding coordinate system**. It is not a
rotation-invariance test, and it does not claim that dimension 42 carries a universal meaning; the claim under
test is only that two independent samples of the same distribution place the
same relations on the same dimensions.

Design
------
The statistical unit is the **replicate pair**. One replicate draws `2 * n_words`
words and splits them into two disjoint halves of equal size, so the halves are
independent samples of the same distribution with no shared vocabulary. Both
halves are mapped independently; the replicate contributes one measurement per
(method, k). Replicates are the top-level unit for uncertainty - never the
pairwise comparisons among them, which are not independent.

Two quantities are reported and kept apart:

* **Retention** - of the relations either half surfaces, how many does both?
  Reported **once per (model, replicate)**, not once per method: the four
  methods are deliberately matched on relation eligibility and the evaluation
  universe, so their relation sets are identical by construction and four copies
  of one number would be four copies of one number. Relations surfaced by only
  one half are counted, never dropped.
* **Top-k dimension agreement** - among relations both halves surfaced, do the
  runs choose the same dimensions? This *is* method-specific and is the primary
  comparative metric. Chance-corrected against the exact expected Jaccard of two
  independent uniform k-subsets, and cross-checked against the empirical
  matched_random control.

Controls
--------
The same four methods and the same score-matrix contract as Experiment 3:
weinterpret_rsca, frequency_only, mean_difference, matched_random. All four see
the identical relation set, the identical number of selected dimensions, and the
identical evaluation universe.

Usage
-----
    python -m experiments.mapping_stability.run --config mapping_stability.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from collections import defaultdict

import numpy as np

from src.data.vocabulary import sample_words
from src.embeddings.base import ArrayModel, materialize
from src.evaluation import mapping_reproducibility as mrep
from src.evaluation import relation_discrimination as rd
from src.evaluation import relation_pairs as rf
from src.runs import provenance, readiness
from src.runs import shards as shard_mod
from src.runs.progress import ExperimentProgress
from src.runs.record import RunRecord
from src.runs.registry import load_config, sense_strategy
from src.senses import cache as sense_cache
from src.statistics import inference
from src.statistics.plan import AnalysisPlan
from src.weinterpret import core

RESEARCH_QUESTION = "are_the_mappings_stable_across_independent_samples"
REFERENCE_METHOD = "weinterpret_rsca"


def build_model(spec, words, seed, synthetic_dims: int = 64):
    if spec == "synthetic":
        rng = np.random.default_rng(seed)
        return ArrayModel(
            {w: rng.normal(size=synthetic_dims) for w in words}, name="synthetic"
        )
    from src.runs.registry import embedding_model

    return materialize(embedding_model(spec), words)


def sampling_frame(cfg) -> tuple[list[str], dict]:
    """The frozen vocabulary frame both samples are drawn from.

    Built once and shared across every method, model, replicate and sample size,
    so no comparison is confounded by a different underlying word universe. All
    inference in this experiment is conditional on this frame: it is a fixed
    2,000-word sampling frame, not a random draw from English, and the results
    describe reproducibility within it.

    Ordering policy is lexicographic ascending after de-duplication, applied
    before hashing, so the identity does not depend on the order WordNet happened
    to enumerate lemmas in.
    """
    from src.data.vocabulary import pos_extended_lemmas, wordnet_noun_lemmas

    if cfg["vocabulary"].get("frame") == "pos_extended":
        composition = {k: int(v) for k, v in cfg["vocabulary"]["composition"].items()}
        frame, source, pool_size = (pos_extended_lemmas(composition), "pos_extended_lemmas",
                                    sum(composition.values()))
    else:
        pool_size = int(cfg["vocabulary"]["pool_size"])
        frame, source = sorted(set(wordnet_noun_lemmas(pool_size))), "wordnet_noun_lemmas"
    digest = hashlib.sha256("\x1f".join(frame).encode()).hexdigest()
    return frame, {
        "frame_source": source,
        "frame_requested_size": pool_size,
        "frame_size": len(frame),
        "frame_ordering_policy": "lexicographic ascending, de-duplicated, "
                                 "applied before hashing",
        "frame_sha256": digest,
        "inference_conditional_on_frame": True,
    }


def draw_replicate(cfg, replicate: int, frame=None, n_words=None):
    """Two independent, equal-sized samples from the same vocabulary pool.

    `sample_mode: independent` (the default) draws each half separately from the
    pool, so whatever word overlap the distribution produces is kept. That is
    what "two independent samples from the same vocabulary distribution" means,
    and the overlap is recorded per replicate rather than engineered away.

    `sample_mode: disjoint` partitions one larger draw instead, forcing zero
    word overlap. Retained as a configurable option because it is the strictest
    reading of independence, but it is **not** the default: an engineering probe
    found that forcing disjointness collapses relation retention to 1.5-1.9%
    (11-14 shared relations per replicate), because relations are derived from
    word *pairs* and two disjoint word sets share no pairs. Agreement estimated
    on ~12 relations would rest on a small and systematically common subset.
    Raising the sample size makes this worse, not better - at 800 words per half
    only 6-8 relations were shared.
    """
    vocab = dict(cfg["vocabulary"])
    n = int(n_words if n_words is not None else vocab["n_words"])
    base_seed = int(cfg.get("replicate_seed_base", 1000))
    mode = str(cfg.get("sample_mode", "independent"))
    if frame is None:
        frame, _ = sampling_frame(cfg)
    # Seeds are offset by sample size so the 250- and 750-word conditions do not
    # reuse the 500-word draws.
    offset = base_seed + 100_000 * n

    if mode == "disjoint":
        words = sample_words(n_words=2 * n, seed=offset + replicate, candidates=frame)
        if len(words) < 2 * n:
            raise RuntimeError(
                f"replicate {replicate}: frame yielded {len(words)} words, "
                f"need {2 * n} for two disjoint halves of {n}")
        order = np.random.default_rng(offset + replicate).permutation(len(words))
        return ([words[i] for i in sorted(order[:n])],
                [words[i] for i in sorted(order[n:2 * n])])

    if mode != "independent":
        raise ValueError(f"unknown sample_mode {mode!r}")
    left = sample_words(n_words=n, seed=offset + 2 * replicate, candidates=frame)
    right = sample_words(n_words=n, seed=offset + 2 * replicate + 1, candidates=frame)
    if left == right:
        raise RuntimeError(f"replicate {replicate}: both samples drew the same words")
    return left, right


def word_overlap(left, right) -> float:
    """Jaccard overlap of the two halves' vocabularies.

    Recorded per replicate because it is the covariate that governs relation
    retention: forcing it to zero drove retention from ~0.10 to ~0.015 in the
    pre-run probe. A reader must be able to see it, not infer it.
    """
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if (a | b) else 0.0


def map_sample(cfg, spec, words, senses, wi_config, seed):
    """One half's mapping plus every method's score matrix over its relations."""
    model = build_model(spec, words, seed)
    pairs = [(a, b) for i, a in enumerate(words) for b in words[i + 1:]]
    result = core.run(words, model, senses, wi_config, pairs=pairs)
    ranked = rf.rank_relations(result.mapping)
    relations = [relation for relation, _dims, _score in ranked]

    buckets: dict = {relation: [] for relation in relations}
    wanted = {tuple(sorted(r)) for r in relations}
    canonical = {tuple(sorted(r)): r for r in relations}
    for a, b in pairs:
        path = senses.path(a, b)
        if not path:
            continue
        for i in range(len(path) - 1):
            key = tuple(sorted((path[i], path[i + 1])))
            if key in wanted:
                buckets[canonical[key]].append((a, b))

    matrices = {
        "weinterpret_rsca": rd.weinterpret_rsca_scores(
            result.normalized, relations, model.n_dims),
        "frequency_only": rd.frequency_only_scores(
            result.frequency_matrix, relations, model.n_dims),
        "mean_difference": rd.mean_difference_scores(
            buckets, model, relations, model.n_dims),
        "matched_random": rd.matched_random_scores(relations, model.n_dims, seed),
    }
    # Matched evaluation universe: keep only relations every method can score.
    # Without this, retention would silently vary with score availability rather
    # than with what the sample actually recovered.
    common = [r for r in relations if all(m.get(r) is not None for m in matrices.values())]
    return {
        "model": model,
        "relations": common,
        "support": buckets,          # relation -> supporting discovery word pairs
        "n_ranked": len(relations),
        "n_dropped_unscorable": len(relations) - len(common),
        "matrices": matrices,
        "coverage": result.mapping.coverage,
        "n_labelled_dims": len(result.mapping.covered_dims),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="mapping_stability.yaml")
    parser.add_argument("--results", default=None)
    parser.add_argument("--replicates", type=int, default=None,
                        help="override for engineering benchmarks only")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    plan = AnalysisPlan.from_config(cfg)
    readiness.require_ready(cfg, "mapping_stability", plan)
    tier = provenance.infer_tier(cfg)
    data_versions = provenance.data_versions()

    results_root = args.results or "results/mapping_stability"
    methods = list(cfg.get("primary_methods", rd.PRIMARY_METHODS))
    k_values = [int(cfg.get("dims_per_relation", 2))] + [
        int(k) for k in cfg.get("secondary_dims_per_relation", ())
    ]
    primary_k = k_values[0]
    n_replicates = args.replicates or int(cfg["n_replicates"])
    min_shared = int(cfg.get("min_shared_relations", 10))
    primary_n = int(cfg["vocabulary"]["n_words"])

    # The primary condition is the sole hypothesis test. The secondary sample
    # sizes are a descriptive learning curve: same frame, same methods, same
    # metrics, fewer replicates, and no model-level estimand of their own.
    conditions = [(primary_n, n_replicates, True)]
    for size in cfg.get("secondary_sample_sizes", ()):
        conditions.append((int(size),
                           int(cfg.get("secondary_n_replicates", 10)), False))

    senses = sense_cache.wrap(sense_strategy(cfg.get("sense_strategy", "mfs")),
                              enabled=cfg.get("cache_paths", True))
    wi_config = core.WeInterpretConfig(**cfg.get("weinterpret", {}))
    frame, frame_provenance = sampling_frame(cfg)
    declared = cfg.get("vocabulary_frame_sha256")
    if declared and declared != frame_provenance["frame_sha256"]:
        raise RuntimeError(
            f"sampling frame hash mismatch: config pins {declared} but the frame "
            f"built here hashes to {frame_provenance['frame_sha256']}. Every "
            "comparison in this experiment is conditional on the frame, so a "
            "different frame is a different experiment.")
    print(f"[frame] {frame_provenance['frame_size']} words, "
          f"sha256 {frame_provenance['frame_sha256'][:16]}... "
          f"({frame_provenance['frame_ordering_policy']})")

    manifest = shard_mod.RunManifest(root=results_root, experiment="mapping_stability")
    # Must match `Shard.key` exactly (`<model>__seed<n>`). A planned key the
    # shards never produce leaves the manifest permanently pending, and
    # `finalize` then refuses a run that in fact completed every shard.
    manifest.planned = [
        shard_mod.Shard(root=results_root, model=f"{spec}__n{size}", seed=r).key
        for spec in cfg["embedding_models"]
        for size, reps, _primary in conditions
        for r in range(reps)
    ]
    manifest.provenance = {"config": args.config, "conditions": conditions,
                           "k_values": k_values, "methods": methods,
                           **frame_provenance}
    manifest.save()

    total = len(manifest.planned) * len(methods) * len(k_values)
    del n_replicates
    bar = ExperimentProgress("mapping_stability", total=total,
                             enabled=not args.no_progress, show_sanity=False)
    bar.__enter__()
    written, resumed = 0, 0
    by_method: dict = defaultdict(lambda: defaultdict(list))

    for spec in cfg["embedding_models"]:
      for sample_size, n_reps, is_primary in conditions:
        for replicate in range(n_reps):
            shard = shard_mod.Shard(root=results_root,
                                    model=f"{spec}__n{sample_size}", seed=replicate)
            # Resume: a committed shard is complete and immutable. Recomputing it
            # would be wasted work at best, and at worst would silently replace a
            # result produced under different code.
            if os.path.isdir(shard.shard_path):
                manifest.mark_completed(shard.key)
                bar.note(f"  [resume] {shard.key} already committed")
                resumed += 1
                continue
            shard.begin()
            try:
                left_words, right_words = draw_replicate(
                    cfg, replicate, frame=frame, n_words=sample_size)
                left = map_sample(cfg, spec, left_words, senses, wi_config, replicate)
                right = map_sample(cfg, spec, right_words, senses, wi_config, replicate)
                model_name = getattr(left["model"], "name", str(spec))
                n_dims = left["model"].n_dims

                held = mrep.retention(left["relations"], right["relations"])
                if held["n_shared"] < min_shared:
                    raise RuntimeError(
                        f"{model_name} replicate {replicate}: only "
                        f"{held['n_shared']} shared relations (need {min_shared}). "
                        "Agreement cannot be estimated.")

                # Retention: one record per (model, replicate). Identical across
                # methods by construction - see the module docstring.
                shard.add_record(RunRecord(
                    research_question=RESEARCH_QUESTION,
                    experiment="mapping_stability", method="relation_retention",
                    embedding_model=model_name,
                    dataset=cfg.get("dataset", "wordnet-nouns"),
                    split="independent_sample", seed=replicate,
                    hyperparameters={
                        **wi_config.as_dict(),
                        "n_words_per_sample": len(left_words),
                        "sample_mode": str(cfg.get("sample_mode", "independent")),
                        "condition": "primary" if is_primary else "sampling_fraction",
                        "outcome": "relation_availability_retention",
                        "outcome_note":
                            "property of the sampling and extraction pipeline, "
                            "NOT evidence that WeInterpret itself is stable: all "
                            "four methods share one eligible relation universe",
                        **frame_provenance,
                        "matched_across_methods": True,
                        "analysis_plan": plan.as_dict()},
                    transformation_or_intervention="independent_vocabulary_sample",
                    metrics={
                        **{k: float(v) for k, v in held.items()},
                        "coverage_a": left["coverage"], "coverage_b": right["coverage"],
                        "n_labelled_dims_a": float(left["n_labelled_dims"]),
                        "n_labelled_dims_b": float(right["n_labelled_dims"]),
                        "n_dropped_unscorable_a": float(left["n_dropped_unscorable"]),
                        "n_dropped_unscorable_b": float(right["n_dropped_unscorable"]),
                        "word_overlap": word_overlap(left_words, right_words),
                    },
                    evidence_tier=tier, data_versions=data_versions,
                ).as_dict())
                written += 1
                shard.add_relation_row({
                    "model": model_name, "replicate": replicate,
                    "measure": "retention",
                    "word_overlap": word_overlap(left_words, right_words), **held})

                # -- SECONDARY (descriptive): evidence overlap --------------
                #
                # Two samples from one frame share words, so a relation can be
                # supported by some of the same discovery pairs in both runs.
                # Agreement on such a relation may be resampling consistency
                # rather than out-of-sample stability, so agreement is split by
                # whether the supporting pairs overlapped at all. Relations are
                # aggregated within this replicate; the replicate is what enters
                # the across-replicate summary.
                strata = mrep.stratified_agreement(
                    mrep.relation_dimensions(
                        left["matrices"][REFERENCE_METHOD], left["relations"], primary_k),
                    mrep.relation_dimensions(
                        right["matrices"][REFERENCE_METHOD], right["relations"], primary_k),
                    left["support"], right["support"], n_dims=n_dims, k=primary_k)
                per_relation = strata.pop("per_relation")
                for row in per_relation:
                    shard.add_pair_rows([{
                        "model": model_name, "replicate": replicate,
                        "n_words_per_sample": sample_size, **row}])
                shard.add_relation_row({
                    "model": model_name, "replicate": replicate,
                    "n_words_per_sample": sample_size,
                    "measure": "evidence_overlap", **strata})
                shard.add_record(RunRecord(
                    research_question=RESEARCH_QUESTION,
                    experiment="mapping_stability", method="evidence_overlap",
                    embedding_model=model_name,
                    dataset=cfg.get("dataset", "wordnet-nouns"),
                    split="independent_sample", seed=replicate,
                    hyperparameters={
                        "metric_role": "SECONDARY descriptive - separates "
                                       "resampling consistency from out-of-sample "
                                       "stability; never a gate or a threshold",
                        "reference_method": REFERENCE_METHOD,
                        "dims_per_relation": primary_k,
                        "condition": "primary" if is_primary else "sampling_fraction",
                        "n_words_per_sample": sample_size,
                        **frame_provenance},
                    transformation_or_intervention="supporting_pair_strata",
                    metrics={key: float(value) for key, value in strata.items()},
                    evidence_tier=tier, data_versions=data_versions,
                ).as_dict())
                written += 1

                for k in k_values:
                    for method in methods:
                        started = time.time()
                        report = mrep.replicate_report(
                            left["matrices"][method], right["matrices"][method],
                            left["relations"], right["relations"],
                            n_dims=n_dims, k=k)
                        shard.add_relation_row({
                            "model": model_name, "replicate": replicate,
                            "method": method, "measure": "agreement", **report})
                        if k == primary_k and is_primary:
                            by_method[(model_name, method)][replicate] = \
                                report["chance_corrected"]
                        shard.add_record(RunRecord(
                            research_question=RESEARCH_QUESTION,
                            experiment="mapping_stability", method=method,
                            embedding_model=model_name,
                            dataset=cfg.get("dataset", "wordnet-nouns"),
                            split="independent_sample", seed=replicate,
                            hyperparameters={
                                **wi_config.as_dict(), "dims_per_relation": k,
                                "is_primary_k": k == primary_k,
                                "condition": "primary" if is_primary
                                             else "sampling_fraction",
                                "n_words_per_sample": sample_size,
                                "statistical_unit": "replicate_pair",
                                "top_level_replicate": "replicate_pair",
                                "outcome": "chance_corrected_topk_agreement",
                                **frame_provenance,
                                "analysis_plan": plan.as_dict()},
                            transformation_or_intervention=f"k={k}",
                            metrics={k2: float(v) for k2, v in report.items()},
                            evidence_tier=tier, data_versions=data_versions,
                            runtime_seconds=round(time.time() - started, 3),
                        ).as_dict())
                        written += 1
                        bar.start_condition(model_name, replicate, f"k={k}/{method}")
                        bar.finish_condition(written=True)

            except Exception as exc:
                shard.abandon()
                manifest.mark_failed(shard.key, f"{type(exc).__name__}: {exc}")
                bar.note(f"  [ABORT] {shard.key}: {exc}")
                bar.__exit__()
                summary = shard_mod.finalize(manifest)
                print(f"\nRUN ABORTED: {summary['reason']}")
                if hasattr(senses, "close"):
                    senses.close()
                return 1

            shard.commit({"n_shared_relations": held["n_shared"],
                          "n_relations_a": held["n_relations_a"],
                          "n_relations_b": held["n_relations_b"]})
            manifest.mark_completed(shard.key)
            bar.note(f"  [shard committed] {shard.key}")

    # -- model-level: replicates are the top-level unit --------------------
    for (model_name, method), values in by_method.items():
        series = [v for _, v in sorted(values.items()) if not np.isnan(v)]
        if not series:
            continue
        interval = plan.interval(series, seed=0)
        RunRecord(
            research_question=RESEARCH_QUESTION, experiment="mapping_stability",
            method=f"model_level_{method}", embedding_model=model_name,
            dataset=cfg.get("dataset", "wordnet-nouns"),
            split="independent_sample", seed=-1,
            hyperparameters={"estimand": "chance-corrected top-k agreement",
                             "dims_per_relation": primary_k,
                             "top_level_replicate": "replicate_pair",
                             "analysis_plan": plan.as_dict()},
            transformation_or_intervention=f"k={primary_k}",
            metrics={"mean": float(np.mean(series)), "ci_low": interval.low,
                     "ci_high": interval.high, "n_replicates": float(len(series))},
            evidence_tier=tier, data_versions=data_versions,
        ).save_into(results_root)
        written += 1

    # -- paired comparisons against the reference method -------------------
    for model_name in {m for m, _ in by_method}:
        reference = by_method[(model_name, REFERENCE_METHOD)]
        for method in methods:
            if method == REFERENCE_METHOD:
                continue
            other = by_method[(model_name, method)]
            common = sorted(set(reference) & set(other))
            paired = [(reference[r], other[r]) for r in common
                      if not (np.isnan(reference[r]) or np.isnan(other[r]))]
            if len(paired) < 2:
                continue
            a = np.array([x for x, _ in paired])
            b = np.array([y for _, y in paired])
            test = inference.paired_test(list(a), list(b), test=plan.paired_test,
                                         alternative="two-sided")
            RunRecord(
                research_question=RESEARCH_QUESTION, experiment="mapping_stability",
                method=f"{REFERENCE_METHOD}_vs_{method}", embedding_model=model_name,
                dataset=cfg.get("dataset", "wordnet-nouns"),
                split="independent_sample", seed=-1,
                hyperparameters={"dims_per_relation": primary_k,
                                 "statistical_unit": "replicate_pair",
                                 "analysis_plan": plan.as_dict()},
                transformation_or_intervention=f"k={primary_k}",
                metrics={**{f"paired.{x}": y for x, y in test.items()},
                         "mean_difference": float(np.mean(a - b)),
                         "n_replicates": float(len(paired))},
                evidence_tier=tier, data_versions=data_versions,
            ).save_into(results_root)
            written += 1

    summary = shard_mod.finalize(manifest)
    bar.__exit__()
    if hasattr(senses, "close"):
        senses.close()
    if not summary["finalized"]:
        print(f"\nRUN INCOMPLETE: {summary['reason']}")
        return 1
    print(f"\nRUN COMPLETE: {summary['n_records']} shard records, {written} written, "
          f"{resumed} resumed, {summary['n_relation_rows']} measurement rows "
          f"-> {results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
