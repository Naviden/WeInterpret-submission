"""Experiment 6 mappability gate: can each class be mapped reproducibly?

Decided from ontology and discovery information only. No validation accuracy,
classifier coefficient or test outcome enters any threshold - a class that maps
to unstable dimensions is unmappable regardless of how well the classifier
happens to do on it, and mixing the two would let downstream performance choose
the concepts.

A failing class is reported. Its specification is never revised afterwards.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from typing import Any

import numpy as np
import yaml

CONCEPTS = "configs/concepts/class_concepts.yaml"
GATE = "configs/concepts/mappability_gate.yaml"


def seed_words(cls: dict) -> list[str]:
    """The class's declared terms, from the frozen specification only."""
    if cls.get("terms"):
        return list(cls["terms"])
    return [t for family in cls["concept_families"] for t in family["terms"]]


def class_relations(cls: dict, relations_in_mapping, spec: dict,
                    include_derived_forms: bool = False) -> list[tuple]:
    """Relations reachable from the class's declared synsets.

    A relation is an adjacent WordNet sense pair, exactly as in Experiments 3-5.
    A relation counts for this class when either of its senses is a declared
    synset for the class or is linked to one by an included relation type.
    """
    from nltk.corpus import wordnet as wn

    declared = []
    if cls.get("synsets"):
        declared = list(cls["synsets"])
    else:
        declared = [s for family in cls["concept_families"] for s in family["synsets"]]

    names = set()
    for identifier in declared:
        try:
            synset = wn.synset(identifier)
        except Exception:
            continue
        names.add(synset.name().split(".")[0])
        for kind in spec["relations"]:
            # WordNet's accessors are plural (`hypernyms`, not `hypernym`); a
            # missing accessor raises rather than returning an empty list.
            accessor = getattr(synset, kind + "s", None) or getattr(synset, kind, None)
            if accessor is None:
                raise AttributeError(
                    f"WordNet Synset has no relation accessor for {kind!r}")
            for neighbour in accessor():
                names.add(neighbour.name().split(".")[0])
        if include_derived_forms:
            from src.data.concept_vocabulary import derived_non_noun_forms
            names.update(derived_non_noun_forms(identifier))
    return [r for r in relations_in_mapping if set(r) & names]


def class_dimension_scores(scores_by_relation, relations, n_dims: int) -> np.ndarray:
    """Mean over the class's relations, per the frozen aggregation rule."""
    vectors = [scores_by_relation[r] for r in relations if r in scores_by_relation]
    if not vectors:
        return np.zeros(n_dims)
    return np.mean(np.vstack(vectors), axis=0)


def run(config: str = "downstream_validation.yaml", *, frame: list[str] | None = None,
        strategy: str = "mfs", include_derived_forms: bool = False) -> dict[str, Any]:
    from experiments.relation_comparison import run as mc
    from src.data import concept_vocabulary as cv
    from src.data.vocabulary import wordnet_noun_lemmas
    from src.evaluation import mapping_reproducibility as mrep
    from src.evaluation import relation_discrimination as rd
    from src.evaluation import relation_pairs as rf
    from src.runs.registry import sense_strategy
    from src.senses import cache as sense_cache
    from src.weinterpret import core

    started = time.time()
    spec = yaml.safe_load(open(CONCEPTS, encoding="utf-8"))
    gate = yaml.safe_load(open(GATE, encoding="utf-8"))["thresholds"]
    senses = sense_cache.wrap(sense_strategy(strategy), enabled=True)
    wi = core.WeInterpretConfig(top_percent=5.0, min_count=100,
                                normalization="rsca", top_threshold=0.05,
                                tie_tolerance=1e-12)
    models = ["all-mpnet-base-v2", "all-MiniLM-L6-v2"]
    methods = list(rd.PRIMARY_METHODS)
    k = int(spec["selection"]["dimensions_per_class"])
    frame = sorted(set(frame)) if frame is not None else sorted(set(wordnet_noun_lemmas(2000)))

    # TASK-CONDITIONED vocabulary. The generic frame covers 6.4% of the class
    # concepts on average and 0% for joy and anger, so a generic discovery run
    # cannot reach them at all; that finding is preserved separately and is not
    # overwritten here.
    #
    # Stability samples hold the concept ANCHORS FIXED and redraw only the
    # random remainder, each sample staying at exactly 500 words. Stability
    # measured this way is explicitly CONDITIONAL ON FIXED ANCHORS: it asks
    # whether a class's dimensions survive a change of surrounding vocabulary,
    # not whether the anchors themselves would be recovered.
    built = cv.build(spec, frame, include_derived_forms=include_derived_forms)
    samples = [cv.resample_remainder(built, frame, seed=7000 + draw)
               for draw in range(int(gate["n_discovery_samples"]))]
    for words in samples:
        assert len(words) == int(gate["discovery_sample_size"])

    results: dict[str, Any] = {}
    for model_spec in models:
        per_sample = []
        for words in samples:
            model = mc.build_model(model_spec, words, 0)
            pairs = [(a, b) for i, a in enumerate(words) for b in words[i + 1:]]
            outcome = core.run(words, model, senses, wi, pairs=pairs)
            relations = [r for r, _d, _s in rf.rank_relations(outcome.mapping)]
            buckets = {r: [] for r in relations}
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
            matrices = mc.score_matrices({}, outcome, model, relations, buckets,
                                         model.n_dims, 0)
            words_matrix = model.as_matrix(words)
            per_sample.append({"relations": relations, "matrices": matrices,
                               "n_dims": model.n_dims, "coords": words_matrix,
                               "words": words})

        for dataset, payload in spec["datasets"].items():
            for cls in payload["classes"]:
                name = cls["canonical_name"]
                key = f"{model_spec}|{dataset}|{name}"
                picks, polarities, counts = [], [], []
                for sample in per_sample:
                    relations = class_relations(cls, sample["relations"], spec,
                                                include_derived_forms)
                    counts.append(len(relations))
                    if len(relations) < gate["min_eligible_relations"]:
                        picks.append(None)
                        continue
                    per_method = {}
                    for method in methods:
                        vector = class_dimension_scores(
                            sample["matrices"][method], relations, sample["n_dims"])
                        per_method[method] = tuple(rd.select_dimensions(vector, k))
                    picks.append(per_method)
                    # Polarity from discovery coordinates of the class's seeds.
                    seeds = [w for w in seed_words(cls) if w in sample["words"]]
                    top = per_method["weinterpret_rsca"][0]
                    column = sample["coords"][1][:, top]
                    index = {w: i for i, w in enumerate(sample["coords"][0])}
                    values = [column[index[w]] for w in seeds if w in index]
                    polarities.append(1 if (values and float(np.mean(values))
                                            >= float(column.mean())) else -1)

                usable = [p for p in picks if p]
                overlaps = []
                n_dims = per_sample[0]["n_dims"]
                for i in range(len(usable)):
                    for j in range(i + 1, len(usable)):
                        a = set(usable[i]["weinterpret_rsca"])
                        b = set(usable[j]["weinterpret_rsca"])
                        raw = len(a & b) / len(a | b) if a | b else 0.0
                        chance = mrep.expected_jaccard(n_dims, k)
                        overlaps.append((raw - chance) / (1 - chance))
                consistency = (max(collections.Counter(polarities).values())
                               / len(polarities)) if polarities else 0.0
                equal_counts = all(len(set(len(v) for v in p.values())) == 1
                                   and next(iter(map(len, p.values()))) == k
                                   for p in usable)
                overlap = float(np.mean(overlaps)) if overlaps else 0.0

                failures = []
                if min(counts) < gate["min_eligible_relations"]:
                    failures.append(f"only {min(counts)} eligible relations "
                                    f"(need {gate['min_eligible_relations']})")
                if len(usable) < len(picks):
                    failures.append(f"{len(picks) - len(usable)} discovery samples "
                                    "could not supply a dimension set")
                if overlap < gate["min_chance_corrected_topk_overlap"]:
                    failures.append(
                        f"chance-corrected top-{k} overlap {overlap:.3f} < "
                        f"{gate['min_chance_corrected_topk_overlap']}")
                if consistency < gate["min_polarity_consistency"]:
                    failures.append(f"polarity consistency {consistency:.2f} < "
                                    f"{gate['min_polarity_consistency']}")
                if not equal_counts:
                    failures.append("methods could not supply equal dimension counts")

                results[key] = {
                    "model": model_spec, "dataset": dataset, "class": name,
                    "n_relations_per_sample": counts,
                    "chance_corrected_overlap": overlap,
                    "polarity_consistency": consistency,
                    "polarities": polarities,
                    "equal_dimension_counts": equal_counts,
                    "passes": not failures, "failures": failures,
                }
    if hasattr(senses, "close"):
        senses.close()
    return {"results": results, "seconds": round(time.time() - started, 1),
            "thresholds": gate, "k": k,
            "vocabulary_sha256": built["vocabulary_sha256"],
            "policy_sha256": built["policy_sha256"],
            "n_anchors": built["n_anchors"],
            "stability_conditional_on_fixed_anchors": True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/external/class_mappability.json")
    args = parser.parse_args(argv)
    report = run()
    print("=" * 84)
    print("EXPERIMENT 6 - CLASS MAPPABILITY GATE (ontology + discovery only)")
    print("=" * 84)
    print(f"{'model':22s} {'dataset':8s} {'class':10s} {'rels':>14s} "
          f"{'overlap':>8s} {'polarity':>9s} {'pass':>5s}")
    for key in sorted(report["results"]):
        row = report["results"][key]
        print(f"{row['model']:22s} {row['dataset']:8s} {row['class']:10s} "
              f"{str(row['n_relations_per_sample']):>14s} "
              f"{row['chance_corrected_overlap']:8.3f} "
              f"{row['polarity_consistency']:9.2f} "
              f"{'YES' if row['passes'] else 'NO':>5s}")
            
    print("\nFAILURES")
    any_failure = False
    for key in sorted(report["results"]):
        row = report["results"][key]
        if row["failures"]:
            any_failure = True
            print(f"  {key}")
            for failure in row["failures"]:
                print(f"    - {failure}")
    if not any_failure:
        print("  none")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, default=str)
    print(f"\n[{report['seconds']}s] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
