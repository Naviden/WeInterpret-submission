"""Section 5.2: held-out relation recovery in native, SPINE and POLAR coordinates.

Every method produces a score per (relation, dimension) from discovery words and
discovery pairs only, and selects k dimensions per relation. A held-out pair is
scored by the mean absolute coordinate difference over the selected dimensions,
each divided by its standard deviation over discovery pairs; the held-out
relation AUC compares pairs whose WordNet path contains the relation with
matched pairs whose path does not. Relations, positives and matched negatives
are fixed before any method is scored and are shared by all methods.

One record is written per (relation, method, model, split, k); intervals are
computed by the scripts in analysis/.

    python -m experiments.relation_comparison.run --config relation_comparison_primary.yaml \
        --results results/relation_comparison/primary/<name> [--models ...] [--seeds ...]
    python -m experiments.relation_comparison.run --config relation_comparison_supporting.yaml \
        --results results/relation_comparison/supporting
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import numpy as np

from src.data.holdout import assert_disjoint, split_vocabulary
from src.embeddings.base import ArrayModel, materialize
from src.evaluation import external_corpus as ec
from src.evaluation import relation_discrimination as rd
from src.evaluation import relation_pairs as rf
from src.runs import provenance, readiness
from src.runs import shards as shard_mod
from src.runs.progress import ExperimentProgress
from src.runs.record import RunRecord
from src.runs.registry import load_config, sense_strategy
from src.senses import cache as sense_cache
from src.statistics.plan import AnalysisPlan
from src.weinterpret import core

RESEARCH_QUESTION = "does_weinterpret_find_more_informative_dimensions"
REFERENCE_METHOD = "weinterpret_rsca"


def build_model(spec, words, seed, synthetic_dims: int = 64, spaces: dict | None = None):
    if spec == "synthetic":
        rng = np.random.default_rng(seed)
        return ArrayModel(
            {w: rng.normal(size=synthetic_dims) for w in words}, name="synthetic"
        )
    from src.runs.registry import embedding_model

    if isinstance(spec, str) and ":" in spec and spaces:
        # a transformed space (spine:<base>, polar:<base>): the fit vocabulary
        # and the space settings come from the config's `transformed_spaces`
        spec = {"name": spec, **spaces}
    source = embedding_model(spec)
    model = materialize(source, words)
    model.space_description = source.describe() if hasattr(source, "describe") else None
    base = getattr(source, "base", None)
    # pair covariates and positive sampling follow the BASE model, so every space
    # of a base model sees identical relations, positives and negatives
    model.covariate_model = materialize(base, words) if base is not None else model
    model.pair_key = base.name if base is not None else model.name
    transform = getattr(source, "_transform", None)
    model.axis_labels = list(getattr(transform, "pairs", []) or []) if getattr(source, "space", "") == "polar" else None
    return model


def build_inputs(cfg):
    """Vocabulary, sense strategy and WeInterpret configuration."""
    from src.data.vocabulary import pos_extended_lemmas, sample_words

    vocab_cfg = dict(cfg.get("vocabulary", {}))
    if vocab_cfg.pop("frame", None) == "pos_extended":      # Appendix: extension beyond nouns
        composition = {k: int(v) for k, v in vocab_cfg.pop("composition").items()}
        vocab_cfg.pop("pool_size", None)
        vocab_cfg["candidates"] = pos_extended_lemmas(composition)
    words = sample_words(**vocab_cfg)
    senses = sense_cache.wrap(sense_strategy(cfg.get("sense_strategy", "mfs")),
                              enabled=cfg.get("cache_paths", True))
    wi_config = core.WeInterpretConfig(**cfg.get("weinterpret", {}))
    return words, senses, wi_config


def check_corpus_hash(corpus, declared) -> None:
    """Refuse a corpus whose content hash differs from the one in the config."""
    actual = corpus.provenance["content_sha256"]
    if declared and declared != actual:
        raise ValueError(
            f"corpus content hash mismatch: config pins {declared} but the local "
            f"corpus hashes to {actual}. The external comparison would not be "
            "the one that was frozen."
        )


def load_corpus(cfg):
    """External corpus for the label-coherence records (not reported in the paper)."""
    name = str(cfg.get("corpus", "synthetic"))
    if name == "synthetic":
        return ec.synthetic_corpus(seed=0)
    if name == "20newsgroups":
        corpus = ec.load_20newsgroups(
            window=cfg.get("corpus_window", "document_level"), allow_download=False
        )
        check_corpus_hash(corpus, cfg.get("corpus_content_sha256"))
        return corpus
    raise ValueError(f"unknown corpus {name!r}")


def score_matrices(cfg, discovery, model, relations, relation_pairs, n_dims, seed,
                   discovery_words=None, info=None):
    """Every method's score matrix, from discovery data only."""
    if cfg.get("relation_selection") == "method_independent":
        from src.evaluation import own_labels as ol
        methods = list(cfg.get("primary_methods", rd.PRIMARY_METHODS))
        own = cfg.get("own_labels", {})
        out = {
            "weinterpret_rsca": ol.orientation_free_rsca(discovery.normalized, relations, n_dims),
            "frequency_only": ol.orientation_free_frequency(discovery.frequency_matrix, relations, n_dims),
            "mean_difference": rd.mean_difference_scores(relation_pairs, model, relations, n_dims),
            "matched_random": rd.matched_random_scores(relations, n_dims, seed),
        }
        is_spine = (getattr(model, "space_description", None) or {}).get("space") == "spine"
        info = info if info is not None else {}
        if "own_top_words" in methods:
            out["own_top_words"], info["own_top_words"] = ol.top_words_scores(
                model, discovery_words, relations, n_dims, top_n=int(own.get("top_n", 10)),
                poles="top" if is_spine else str(own.get("signed_poles", "both")), seed=seed)
        if "own_antonym_axes" in methods and getattr(model, "axis_labels", None):
            out["own_antonym_axes"], info["own_antonym_axes"] = ol.antonym_axis_scores(
                model.axis_labels, relations, n_dims, seed=seed)
        return {m: v for m, v in out.items() if m in methods}
    return {
        "weinterpret_rsca": rd.weinterpret_rsca_scores(
            discovery.normalized, relations, n_dims),
        "frequency_only": rd.frequency_only_scores(
            discovery.frequency_matrix, relations, n_dims),
        "mean_difference": rd.mean_difference_scores(
            relation_pairs, model, relations, n_dims),
        "matched_random": rd.matched_random_scores(relations, n_dims, seed),
    }


def label_score_matrices(matrices, relations, dimensions) -> dict:
    """Transpose each method's (relation -> per-dimension scores) into
    (dimension -> label -> score), the form the budgeted assignment needs.

    A relation `(a, b)` is the label `"a|b"`, which is exactly how the mapping
    names it, so every method is scored against the same label vocabulary.
    """
    active = list(dimensions)
    out: dict[str, dict[int, dict[str, float]]] = {}
    for method, by_relation in matrices.items():
        table: dict[int, dict[str, float]] = {d: {} for d in active}
        for relation in relations:
            scores = by_relation.get(relation)
            if scores is None:
                continue
            label = "|".join(relation)
            for d in active:
                if d < len(scores):
                    table[d][label] = float(scores[d])
        out[method] = table
    return out


def eligible_relations(cfg, mapping, evaluation, seed, bar, model_name="model"):
    """Relations that clear support, availability and balance - before methods run."""
    minimum = int(cfg.get("min_pairs_per_class", rd.MIN_PAIRS_PER_CLASS))
    cap = int(cfg.get("max_relations", 25))
    if cfg.get("relation_selection") == "method_independent":
        # WordNet support on discovery pairs only, in a seeded order no method sees
        from src.evaluation import own_labels as ol
        ranked = [(r, [], float(c)) for r, c in ol.independent_candidates(
            cfg["_discovery_step_counts"], seed=seed, min_pairs=int(cfg.get("min_discovery_pairs", 30)))]
    else:
        ranked = rf.rank_relations(mapping)      # discovery-only score, deterministic
    index = rd.index_pairs_by_relation(evaluation)
    everything = set(range(len(evaluation)))
    bar.note(f"  candidate relations: {len(ranked)} "
             f"(over {len(mapping.covered_dims)} labelled dimensions)")

    selected, diagnostics = [], []
    n_available = 0
    for relation, dims, score in ranked:
        positive_index = index.get(tuple(sorted(relation)), [])
        if len(positive_index) < minimum:
            continue
        positives = [evaluation[i] for i in positive_index]
        negative_index = sorted(everything - set(positive_index))
        if len(negative_index) < minimum:
            continue
        candidates = [evaluation[i] for i in negative_index]
        n_available += 1
        positives, sampling = rd.sample_positives(
            positives, int(cfg.get("max_pairs_per_class", rd.MAX_PAIRS_PER_CLASS)),
            experiment="method_comparison", model=cfg.get("_pair_key", model_name), seed=seed,
            relation=relation)
        negatives, report = rd.match_negatives(positives, candidates, seed=seed)
        report.update(sampling)
        ok, reason = rd.relation_is_eligible(positives, negatives, report, minimum)
        diagnostics.append({
            "relation": "|".join(relation), "eligible": ok, "reason": reason,
            "discovery_score": float(score),
            "n_discovery_dimensions": len(dims), **report,
        })
        if not ok:
            continue
        selected.append((relation, positives, negatives, report, float(score)))
        if len(selected) >= cap:
            break
    return selected, diagnostics, len(ranked), n_available


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="method_comparison.yaml")
    parser.add_argument("--results", default=None)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--models", default=None, help="comma-separated subset of embedding_models (sharding)")
    parser.add_argument("--seeds", default=None, help="comma-separated subset of replication seeds (sharding)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    plan = AnalysisPlan.from_config(cfg)
    readiness.require_ready(cfg, "method_comparison", plan)   # on the full design, before sharding
    if args.models:
        wanted = [m for m in args.models.split(",") if m]
        unknown = [m for m in wanted if m not in cfg["embedding_models"]]
        if unknown:
            raise SystemExit(f"--models not in the config: {unknown}")
        cfg["embedding_models"] = wanted
    if args.seeds:
        wanted_seeds = [int(s) for s in args.seeds.split(",") if s]
        if not set(wanted_seeds) <= set(int(s) for s in cfg["replication"]["seeds"]):
            raise SystemExit("--seeds not in the config")
        cfg["replication"] = {**cfg["replication"], "seeds": wanted_seeds}
    plan = AnalysisPlan.from_config(cfg)
    tier = provenance.config_tier(cfg)

    corpus = load_corpus(cfg)
    data_versions = provenance.data_versions(**{
        f"corpus.{k}": v for k, v in corpus.describe().items()
        if isinstance(v, (str, int, float, bool))
    })

    words, senses, wi_config = build_inputs(cfg)
    methods = list(cfg.get("primary_methods", rd.PRIMARY_METHODS))
    k_values = [int(cfg.get("dims_per_relation", rd.PRIMARY_DIMS_PER_RELATION))] + [
        int(k) for k in cfg.get("secondary_dims_per_relation", ())
    ]
    primary_k = k_values[0]
    min_eligible = int(cfg.get("min_eligible_relations", 10))
    if tier == provenance.SYNTHETIC_VALIDATION:
        min_eligible = int(cfg.get("smoke_min_eligible_relations", min_eligible))

    results_root = args.results or os.path.join("results", "method_comparison")
    manifest = shard_mod.RunManifest(
        root=results_root, experiment="method_comparison",
        planned=[f"{m}__seed{s}".replace("/", "_")
                 for m in cfg["embedding_models"] for s in plan.seeds],
        provenance={
            "primary_metric": "held_out_relation_auc",
            "primary_methods": methods,
            "dims_per_relation_primary": primary_k,
            "dims_per_relation_secondary": k_values[1:],
            "min_pairs_per_class": cfg.get("min_pairs_per_class"),
            "max_abs_pair_smd": cfg.get("max_abs_pair_smd"),
            "corpus": corpus.describe(),
            "wordnet_path_policy": provenance.WORDNET_PATH_POLICY,
            "dependency_versions": provenance.dependency_versions(),
        },
    )
    manifest.save()

    total = len(manifest.planned) * len(methods) * (len(k_values) + 1)
    bar = ExperimentProgress("method_comparison", total=total,
                             enabled=not args.no_progress, show_sanity=False)
    bar.__enter__()
    written = 0
    auc_by_seed: dict = defaultdict(lambda: defaultdict(list))
    selections: dict = defaultdict(dict)

    for model_spec in cfg["embedding_models"]:
        for seed in plan.seeds:
            shard = shard_mod.Shard(root=results_root, model=str(model_spec), seed=seed)
            shard.begin()
            try:
                split = split_vocabulary(
                    words, seed=seed,
                    discovery_fraction=cfg.get("discovery_fraction", 0.6))
                leakage = assert_disjoint(split)
                model = build_model(model_spec, words, seed,
                                    cfg.get("synthetic_dims", 64),
                                    spaces=cfg.get("transformed_spaces"))
                model_name = getattr(model, "name", str(model_spec))
                bar.note(f"{model_name} seed={seed}: "
                         f"{leakage['n_discovery_words']}/{leakage['n_evaluation_words']} "
                         f"words, disjoint={leakage['disjoint']}")

                discovery = core.run(split.discovery, model, senses, wi_config,
                                     pairs=split.discovery_pairs())
                evaluation = rf.build_evaluation_pairs(
                    split.evaluation_pairs(), senses,
                    getattr(model, "covariate_model", model))
                cfg["_pair_key"] = getattr(model, "pair_key", model_name)
                if cfg.get("relation_selection") == "method_independent":
                    from src.evaluation import own_labels as ol
                    cfg["_discovery_step_counts"] = ol.discovery_step_counts(
                        split.discovery_pairs(), senses)
                selected, diagnostics, n_candidates, n_available = eligible_relations(
                    cfg, discovery.mapping, evaluation, seed, bar, model_name)
                bar.note(f"  candidates={n_candidates} available={n_available} "
                         f"eligible={len(selected)}")
                if len(selected) < min_eligible:
                    raise RuntimeError(
                        f"{model_name} seed={seed}: only {len(selected)} eligible "
                        f"relations (need {min_eligible}). Aborting before any "
                        "method is evaluated.")

                relations = [r for r, _, _, _, _ in selected]
                # discovery pairs whose path contains each selected relation
                wanted = {tuple(sorted(r)) for r in relations}
                buckets: dict = {r: [] for r in relations}
                canonical = {tuple(sorted(r)): r for r in relations}
                for a, b in split.discovery_pairs():
                    path = senses.path(a, b)
                    if not path:
                        continue
                    for i in range(len(path) - 1):
                        key = tuple(sorted((path[i], path[i + 1])))
                        if key in wanted:
                            buckets[canonical[key]].append((a, b))
                discovery_pairs_for = buckets
                scale = rd.discovery_scale(
                    model, split.discovery_pairs()[:4000], model.n_dims, seed=seed)
                own_info: dict = {}
                matrices = score_matrices(cfg, discovery, model, relations,
                                          discovery_pairs_for, model.n_dims, seed,
                                          discovery_words=list(split.discovery), info=own_info)
                fallback_counts: dict = {}
                if cfg.get("missing_scores") == "matched_random":
                    # a method that produced no score for a selected relation gets the
                    # null selection for it, so every method is scored on every relation
                    null = rd.matched_random_scores(relations, model.n_dims, seed)
                    for method_name, table in matrices.items():
                        missing = [r for r in relations if r not in table]
                        fallback_counts[method_name] = len(missing)
                        for r in missing:
                            table[r] = null[r]

                for k in k_values:
                    for method in methods:
                        started = time.time()
                        aucs = []
                        for relation, positives, negatives, report, dscore in selected:
                            scores = matrices.get(method, {}).get(relation)
                            if scores is None:
                                continue
                            dims = rd.select_dimensions(scores, k)
                            benchmark = rd.RelationBenchmark(
                                relation=relation, method=method,
                                dims_per_relation=k, dimensions=tuple(dims),
                                positive_scores=rd.pair_scores(
                                    positives, model, dims, scale),
                                negative_scores=rd.pair_scores(
                                    negatives, model, dims, scale),
                                selection_scores=tuple(float(scores[d]) for d in dims),
                                extra={"discovery_score": dscore,
                                       **{f"balance.{a}": b for a, b in report.items()
                                          if isinstance(b, (int, float, bool))}},
                            )
                            shard.add_relation_row(benchmark.as_row(model_name, seed))
                            aucs.append(benchmark.auc)
                            if k == primary_k:
                                selections[(model_name, method, relation)][seed] = dims

                        if not aucs:
                            continue
                        if k == primary_k:
                            auc_by_seed[(model_name, method)][seed] = list(aucs)
                        metrics = {f"auc.{a}": b for a, b in
                                   plan.summarize(aucs, seed=seed).items()}
                        metrics.update({
                            "n_relations": float(len(aucs)),
                            "fraction_above_chance": float(np.mean([a > 0.5 for a in aucs])),
                            "dims_per_relation": float(k),
                            "is_primary_k": float(k == primary_k),
                        })
                        shard.add_record(RunRecord(
                            research_question=RESEARCH_QUESTION,
                            experiment="method_comparison", method=method,
                            embedding_model=model_name,
                            dataset=cfg.get("dataset", "wordnet-heldout-relations"),
                            split="held_out", seed=seed,
                            hyperparameters={
                                **wi_config.as_dict(), "dims_per_relation": k,
                                "primary_metric": "held_out_relation_auc",
                                "statistical_unit": "relation",
                                "leakage": leakage, "analysis_plan": plan.as_dict()},
                            transformation_or_intervention=f"k={k}",
                            metrics=metrics, evidence_tier=tier,
                            data_versions=data_versions,
                            runtime_seconds=round(time.time() - started, 3),
                        ).as_dict())
                        written += 1
                        bar.start_condition(model_name, seed, f"k={k}/{method}")
                        bar.finish_condition(written=True)

                # paired comparisons vs the reference, within relation and seed
                for k in k_values:
                    reference = [r for r in shard.relation_rows
                                 if r["method"] == REFERENCE_METHOD
                                 and r["dims_per_relation"] == k]
                    for method in methods:
                        if method == REFERENCE_METHOD:
                            continue
                        other = {r["relation"]: r for r in shard.relation_rows
                                 if r["method"] == method
                                 and r["dims_per_relation"] == k}
                        pairs = [(r["held_out_relation_auc"],
                                  other[r["relation"]]["held_out_relation_auc"])
                                 for r in reference if r["relation"] in other]
                        if len(pairs) < 2:
                            continue
                        a = np.array([x for x, _ in pairs])
                        b = np.array([y for _, y in pairs])
                        test = plan.compare(a, b, alternative="greater")
                        shard.add_record(RunRecord(
                            research_question=RESEARCH_QUESTION,
                            experiment="method_comparison",
                            method=f"{REFERENCE_METHOD}_vs_{method}",
                            embedding_model=model_name,
                            dataset=cfg.get("dataset", "wordnet-heldout-relations"),
                            split="held_out", seed=seed,
                            hyperparameters={"dims_per_relation": k,
                                             "is_primary_k": k == primary_k,
                                             "analysis_plan": plan.as_dict()},
                            transformation_or_intervention=f"k={k}",
                            metrics={**{f"paired.{x}": y for x, y in test.items()
                                        if isinstance(y, (int, float))},
                                     "mean_auc_difference": float(np.mean(a - b)),
                                     "n_relations": float(len(pairs))},
                            evidence_tier=tier, data_versions=data_versions,
                        ).as_dict())
                        written += 1

                # -- label coherence in an external corpus (NPMI) --------------
                # Recorded for the supporting configuration; not reported in the
                # paper. Every method fills the same label budget.
                budget = ec.StructuralBudget.from_mapping(discovery.mapping)
                label_scores = label_score_matrices(matrices, relations,
                                                    budget.dimensions)
                budget_labels = sorted(budget.label_multiset)
                label_coverage = ec.coverage(budget_labels, corpus)
                # skipped for method-independent relations (no shared label budget)
                npmi_methods = ([] if cfg.get("relation_selection") == "method_independent"
                                else methods)
                for method in npmi_methods:
                    assignment = ec.assign_under_budget(
                        label_scores.get(method, {}), budget,
                        randomize=(method == "matched_random"), seed=seed)
                    rebuilt = ec.StructuralBudget(
                        dimensions=tuple(sorted(assignment)),
                        labels_per_dimension={d: len(v) for d, v in assignment.items()},
                        label_multiset=ec.Counter(
                            x for v in assignment.values() for x in v),
                    )
                    margins = budget.matches(rebuilt)
                    if not all(margins.values()):
                        raise RuntimeError(
                            f"{model_name} seed={seed} {method}: structural budget "
                            f"not preserved {margins}. The NPMI comparison would "
                            "not be conditional on an identical budget.")
                    values = [v for labels in assignment.values()
                              for label in labels
                              if (v := ec.label_npmi(label, corpus)) is not None]
                    shard.add_record(RunRecord(
                        research_question=RESEARCH_QUESTION,
                        experiment="method_comparison",
                        method=f"npmi_{method}", embedding_model=model_name,
                        dataset=cfg.get("dataset", "wordnet-heldout-relations"),
                        split="held_out", seed=seed,
                        hyperparameters={
                            "metric_role": "SECONDARY - label coherence, not "
                                           "dimension selection",
                            "corpus": corpus.name,
                            "corpus_content_sha256":
                                corpus.provenance.get("content_sha256"),
                            "conditional_on_structural_budget": True,
                            **budget.as_dict()},
                        transformation_or_intervention="external_npmi",
                        metrics={
                            "mean_npmi":
                                float(np.mean(values)) if values else float("nan"),
                            "n_scored_labels": float(len(values)),
                            "n_budget_labels": float(len(budget_labels)),
                            "label_coverage": float(label_coverage["label_coverage"]),
                            "n_missing_from_corpus":
                                float(label_coverage["n_missing_from_corpus"]),
                            "n_unlexicalizable":
                                float(label_coverage["n_unlexicalizable"]),
                            **{f"margin.{a}": float(b) for a, b in margins.items()},
                        },
                        evidence_tier=tier, data_versions=data_versions,
                    ).as_dict())
                    written += 1
                    bar.start_condition(model_name, seed, f"npmi/{method}")
                    bar.finish_condition(written=True)

                for row in diagnostics:
                    shard.add_pair_rows([{**row, "model": model_name, "seed": seed}])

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

            shard.commit({"leakage": leakage, "n_eligible_relations": len(selected),
                          "n_candidate_relations": n_candidates,
                          "min_pairs_per_class": cfg.get("min_pairs_per_class"),
                          "n_dims": int(model.n_dims),
                          "space": getattr(model, "space_description", None),
                          "relation_selection": cfg.get("relation_selection", "weinterpret_mapping"),
                          "own_labels": own_info, "fallback_relations": fallback_counts,
                          "relations": ["|".join(r) for r in relations]})
            manifest.mark_completed(shard.key)
            bar.note(f"  [shard committed] {shard.key}")

    # -- model-level hierarchical records ---------------------------------
    for (model_name, method), by_seed in auc_by_seed.items():
        if method == REFERENCE_METHOD or not by_seed:
            continue
        reference = auc_by_seed.get((model_name, REFERENCE_METHOD), {})
        differences = {s: [x - y for x, y in zip(reference.get(s, []), v)]
                       for s, v in by_seed.items() if reference.get(s)}
        differences = {s: v for s, v in differences.items() if v}
        if not differences:
            continue
        ci = plan.hierarchical_interval(differences, seed=0)
        seed_means = [float(np.mean(v)) for v in differences.values()]
        RunRecord(
            research_question=RESEARCH_QUESTION, experiment="method_comparison",
            method=f"model_level_{REFERENCE_METHOD}_vs_{method}",
            embedding_model=model_name,
            dataset=cfg.get("dataset", "wordnet-heldout-relations"),
            split="held_out", seed=-1,
            hyperparameters={"estimand": "AUC(weinterpret_rsca) - AUC(baseline)",
                             "dims_per_relation": primary_k,
                             "top_level_replicate": "seed",
                             "ci_method": "hierarchical_bootstrap(seeds, relations)",
                             "analysis_plan": plan.as_dict()},
            transformation_or_intervention=f"k={primary_k}",
            metrics={"estimand_mean": float(np.mean(seed_means)),
                     "estimand_ci_low": ci.low, "estimand_ci_high": ci.high,
                     "n_seeds": float(len(seed_means)),
                     "fraction_seeds_positive": float(np.mean([m > 0 for m in seed_means]))},
            evidence_tier=tier, data_versions=data_versions,
        ).save_into(results_root)
        written += 1

    # -- stability: shared relations only ----------------------------------
    for (model_name, method, relation), by_seed in selections.items():
        seeds = sorted(by_seed)
        if len(seeds) < 2:
            continue
        values = [rd.jaccard(by_seed[a], by_seed[b])
                  for i, a in enumerate(seeds) for b in seeds[i + 1:]]
        RunRecord(
            research_question=RESEARCH_QUESTION, experiment="method_comparison",
            method=f"stability_{method}", embedding_model=model_name,
            dataset=cfg.get("dataset", "wordnet-heldout-relations"),
            split="held_out", seed=-1,
            hyperparameters={"relation": "|".join(relation),
                             "top_k": primary_k,
                             "note": "seed pairs are descriptive, not replicates"},
            transformation_or_intervention="stability",
            metrics={"mean_jaccard": float(np.mean(values)),
                     "min_jaccard": float(np.min(values)),
                     "n_seed_pairs": float(len(values)),
                     "n_seeds_sharing_relation": float(len(seeds))},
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
    print(f"\nRUN COMPLETE: {summary['n_records']} shard records, "
          f"{written} written total, {summary['n_relation_rows']} relation rows "
          f"-> {results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
