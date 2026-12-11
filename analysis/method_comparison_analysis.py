"""Experiment 3 analysis: method comparison on held-out relation discrimination.

Reads frozen run records only. The analysis plan (paired test, alternative,
confidence level, correction, alpha) comes from `configs/method_comparison.yaml`,
so it cannot drift from what was frozen before the run.

Statistical hierarchy, as preregistered:

    held-out word pairs -> one AUC per (relation, seed, method)
                        -> aggregated within seed
                        -> SEEDS are the top-level replicate

The primary comparison is `held_out_relation_auc`: given the same held-out
relation, the same positive and negative pairs, and the same number of
dimensions, does WeInterpret's chosen dimension separate that relation's pairs
better than each baseline's? Every method is scored on an identical benchmark
that was fixed before any method ran, so a method cannot win by being evaluated
on an easier set.

External NPMI is **secondary** and reported separately. It measures whether a
dimension's labels are coherent, not whether the correct dimension was selected.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from src.runs.registry import load_config
from src.statistics import inference
from src.statistics.plan import AnalysisPlan

METHODS = ("weinterpret_rsca", "frequency_only", "mean_difference", "matched_random")
PRIMARY_METHOD = "weinterpret_rsca"
BASELINES = tuple(m for m in METHODS if m != PRIMARY_METHOD)
PRIMARY_K = 2
AUC_KEY = "held_out_relation_auc"      # the column name the driver writes


def load_relations(root: str) -> list[dict]:
    path = f"{root}/per_relation_measurements.jsonl"
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def load_records(root: str) -> list[dict]:
    """Promoted result records only.

    Searches recursively so a record written to a nested directory can never be
    silently dropped, but excludes run markers and the shard scratch tree -
    `RUN_COMPLETE.json`, `run_manifest.json` and each shard's `shard_meta.json`
    describe the run, and counting them as measurements would inflate the record
    census by ten.
    """
    skip = ("RUN_COMPLETE", "run_manifest", "relocation_provenance", "shard_meta")
    scratch = ("_staging", "_shards")
    return [
        json.load(open(path, encoding="utf-8"))
        for path in sorted(glob.glob(f"{root}/**/*.json", recursive=True))
        if not any(token in os.path.basename(path) for token in skip)
        and not any(part in scratch for part in path.split(os.sep))
    ]


def require_complete(root: str, rows: list[dict]) -> None:
    """Refuse to report on a run that did not finish.

    A partial run is not a smaller version of the full one: relations are
    dropped model-by-model and seed-by-seed, so an aggregate over whatever
    happened to be written is an aggregate over a non-random subset.
    """
    problems = []
    if not os.path.exists(f"{root}/RUN_COMPLETE.json"):
        problems.append("no RUN_COMPLETE.json marker")
    if not rows:
        problems.append("per_relation_measurements.jsonl is empty or absent")
    if problems:
        print("REFUSING TO REPORT ON AN INCOMPLETE RUN:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        raise SystemExit(2)


def auc_by_seed(rows, model, method, k=PRIMARY_K) -> dict[int, list[float]]:
    """Per-seed lists of relation-level AUCs; the relation is the unit."""
    out = defaultdict(list)
    for row in rows:
        if (row.get("model") == model and row.get("method") == method
                and int(row.get("dims_per_relation", k)) == k
                and row.get(AUC_KEY) is not None
                and not np.isnan(float(row[AUC_KEY]))):
            out[int(row["seed"])].append(float(row[AUC_KEY]))
    return dict(out)


def paired_by_seed(rows, model, baseline, k=PRIMARY_K) -> dict[int, list[float]]:
    """Within-relation AUC differences: WeInterpret minus a baseline.

    Pairing is within (seed, relation), because the two methods scored the same
    pairs. An unpaired comparison would discard that and inflate the variance.
    """
    indexed: dict[tuple, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if (row.get("model") == model
                and int(row.get("dims_per_relation", k)) == k
                and row.get(AUC_KEY) is not None
                and not np.isnan(float(row[AUC_KEY]))):
            indexed[(int(row["seed"]), row["relation"])][row["method"]] = \
                float(row[AUC_KEY])
    out = defaultdict(list)
    for (seed, _relation), scores in indexed.items():
        if PRIMARY_METHOD in scores and baseline in scores:
            out[seed].append(scores[PRIMARY_METHOD] - scores[baseline])
    return dict(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/method_comparison")
    parser.add_argument("--config", default="method_comparison.yaml")
    args = parser.parse_args(argv)

    rows = load_relations(args.root)
    require_complete(args.root, rows)

    cfg = load_config(args.config)
    plan = AnalysisPlan.from_config(cfg)
    records = load_records(args.root)
    models = sorted({row["model"] for row in rows})

    print("=" * 78)
    print("EXPERIMENT 3 - METHOD COMPARISON ON HELD-OUT RELATION DISCRIMINATION")
    print("=" * 78)
    print(f"records {len(records)} | relation rows {len(rows)} | "
          f"plan: {plan.paired_test}, {plan.correction}, CI {plan.confidence_level}")
    print(f"primary metric: held_out_relation_auc at k={PRIMARY_K} "
          f"| unit: relation | replicate: seed | chance = 0.500")

    # ---- descriptive: mean AUC per method --------------------------------
    print("\n" + "-" * 78)
    print("MEAN HELD-OUT AUC (equal seed weighting)")
    print("-" * 78)
    print(f"{'model':22s} {'method':20s} {'mean AUC':>9s} {'per-seed means':>32s}")
    for model in models:
        for method in METHODS:
            grouped = auc_by_seed(rows, model, method)
            if not grouped:
                continue
            seed_means = [float(np.mean(v)) for _, v in sorted(grouped.items())]
            print(f"{model:22s} {method:20s} {np.mean(seed_means):9.4f} "
                  f"{['%.3f' % v for v in seed_means]!s:>32s}")
        print()

    # ---- primary estimand -------------------------------------------------
    print("-" * 78)
    print("PRIMARY ESTIMAND  AUC(WeInterpret) - AUC(baseline), paired within relation")
    print("equal seed weighting; hierarchical bootstrap (seeds, then relations)")
    print("-" * 78)
    comparisons, pvalues = [], []
    for model in models:
        for baseline in BASELINES:
            grouped = paired_by_seed(rows, model, baseline)
            if not grouped:
                continue
            seed_means = {s: float(np.mean(v)) for s, v in sorted(grouped.items())}
            values = list(seed_means.values())
            comparisons.append({
                "model": model, "baseline": baseline,
                "seed_means": seed_means, "grand": float(np.mean(values)),
                "ci": plan.hierarchical_interval(grouped, seed=0),
                "test": inference.paired_test(values, [0.0] * len(values),
                                              test="wilcoxon",
                                              alternative="greater"),
                "n_relations": {s: len(v) for s, v in sorted(grouped.items())},
            })
            pvalues.append(comparisons[-1]["test"]["p_value"])

    corrected = plan.correct(pvalues)
    for comparison, adjusted, rejected in zip(comparisons, corrected["adjusted"],
                                              corrected["rejected"]):
        comparison["p_adjusted"], comparison["significant"] = adjusted, bool(rejected)

    for comparison in comparisons:
        ci = comparison["ci"]
        print(f"\n{comparison['model']:22s} vs {comparison['baseline']}")
        print(f"   seed means : "
              f"{['%+.4f' % v for v in comparison['seed_means'].values()]}")
        print(f"   relations  : {list(comparison['n_relations'].values())}")
        print(f"   grand mean : {comparison['grand']:+.4f} AUC")
        print(f"   95% CI     : [{ci.low:+.4f}, {ci.high:+.4f}]  "
              f"(hierarchical, n_seeds={ci.n})")
        print(f"   seeds > 0  : "
              f"{sum(1 for v in comparison['seed_means'].values() if v > 0)}"
              f"/{len(comparison['seed_means'])}   "
              f"p={comparison['test']['p_value']:.4f} "
              f"p_adj={comparison['p_adjusted']:.4f} "
              f"{'significant' if comparison['significant'] else 'ns'}")

    # ---- secondary: sensitivity to k -------------------------------------
    print("\n" + "-" * 78)
    print("SECONDARY - sensitivity to dimensions per relation")
    print("-" * 78)
    for k in sorted({int(row.get("dims_per_relation", PRIMARY_K)) for row in rows}):
        for model in models:
            line = [f"  k={k} {model:22s}"]
            for method in METHODS:
                grouped = auc_by_seed(rows, model, method, k=k)
                if grouped:
                    means = [float(np.mean(v)) for v in grouped.values()]
                    line.append(f"{method}={np.mean(means):.4f}")
            if len(line) > 1:
                print("  ".join(line))

    print("\n" + "-" * 78)
    print("INTERPRETATION LIMITS")
    print("-" * 78)
    print("* `mean_difference` is closely aligned with the discrimination score:")
    print("  the benchmark asks which dimension best separates a relation's pairs,")
    print("  and mean_difference selects dimensions by exactly that contrast on the")
    print("  discovery split. It is a strong, near-oracle baseline by construction,")
    print("  not an off-the-shelf competitor. WeInterpret failing to beat it is")
    print("  weak evidence against WeInterpret; beating it would be strong evidence.")
    print("* External NPMI is secondary: label coherence is not dimension selection.")
    print("* Relations, not pairs, are the unit; pair counts do not add power.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
