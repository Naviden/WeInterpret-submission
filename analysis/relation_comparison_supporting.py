"""Section 5.2, supporting representation-space comparison (five splits).

    python -m analysis.relation_comparison_supporting

WeInterpret's held-out relation AUC (k = 2) in native, SPINE and POLAR
coordinates, with candidate relations ranked by WeInterpret's discovery mapping.
Native-minus-space differences pair the per-split mean AUCs of the five shared
vocabulary splits (95% percentile bootstrap, 10,000 resamples, no multiplicity
adjustment); the shared-relation check pairs relations present in both spaces.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

from analysis.relations import AUC_KEY, PRIMARY_METHOD, auc_by_seed, load_relations, require_complete
from src.statistics import inference

ROOT = os.path.join("results", "relation_comparison", "supporting")
BASES = ("all-MiniLM-L6-v2", "all-mpnet-base-v2")


def model_name(base: str, space: str) -> str:
    return base if space == "native" else f"{space}:{base}"


def shared_relation_difference(rows, base, space, k=2):
    by = defaultdict(dict)
    for r in rows:
        if r["method"] == PRIMARY_METHOD and int(r["dims_per_relation"]) == k and r.get(AUC_KEY) is not None:
            by[(r["model"], int(r["seed"]))][r["relation"]] = float(r[AUC_KEY])
    diffs = []
    for seed in sorted({s for (_m, s) in by}):
        a, b = by.get((base, seed), {}), by.get((model_name(base, space), seed), {})
        diffs += [a[rel] - b[rel] for rel in sorted(set(a) & set(b))]
    iv = inference.bootstrap_ci(diffs, level=0.95, n_resamples=10_000, seed=0)
    return iv.point, iv.low, iv.high, len(diffs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)
    rows = load_relations(args.root)
    require_complete(args.root, rows)
    print("Mean held-out relation AUC, k = 2 (mean over splits of the per-split mean)")
    means = {}
    for base in BASES:
        for space in ("native", "spine", "polar"):
            by_seed = auc_by_seed(rows, model_name(base, space), PRIMARY_METHOD)
            means[(base, space)] = {s: float(np.mean(v)) for s, v in by_seed.items()}
            print(f"  {base:18s} {space:7s} {np.mean(list(means[(base, space)].values())):.3f}  "
                  f"(relations per split: {[len(by_seed[s]) for s in sorted(by_seed)]})")
    print("\nNative minus space: paired split means, 95% bootstrap over the five splits")
    for base in BASES:
        for space in ("spine", "polar"):
            nat, oth = means[(base, "native")], means[(base, space)]
            seeds = sorted(set(nat) & set(oth))
            iv = inference.bootstrap_ci([nat[s] - oth[s] for s in seeds], level=0.95, n_resamples=10_000, seed=0)
            m, lo, hi, n = shared_relation_difference(rows, base, space)
            print(f"  {base:18s} native - {space:5s} {iv.point:+.3f} [{iv.low:+.3f}, {iv.high:+.3f}]   "
                  f"shared relations: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n = {n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
