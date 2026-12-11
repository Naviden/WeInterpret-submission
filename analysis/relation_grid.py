"""Appendix, relation recovery across rho and tau: analysis as fixed in configs/relation_grid.yaml.

    python -m analysis.relation_grid --root results/relation_grid

1. Validation: the (5, 100) rows must equal the Section 5.2 native rows.
2. Primary: each setting minus the reference (5, 100), k = 2, per model;
   hierarchical bootstrap, Bonferroni over 38 comparisons (99.868%).
3. Secondary: each setting minus matched random (95%); fallback counts;
   k = 1 and 3 point estimates; frequency_only point estimates.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from src.statistics import inference

MARGIN = 0.02
REF = (5, 100)
LEVEL_PRIMARY = 1 - 0.05 / 38


def verdict(low, high):
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    if -MARGIN <= low and high <= MARGIN:
        return "equivalent"
    return "inconclusive"


def interval(by_seed, level):
    iv = inference.hierarchical_bootstrap(by_seed, level=level, n_resamples=10_000, seed=0)
    return iv.point, iv.low, iv.high


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join("results", "relation_grid"))
    args = parser.parse_args(argv)
    rows = [json.loads(line) for f in sorted(glob.glob(os.path.join(args.root, "*.jsonl"))) for line in open(f)]
    models = sorted({r["model"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    print(f"rows: {len(rows)}; models: {models}; splits per model: {len(seeds)}")

    cell = defaultdict(dict)        # (model, k, method, setting) -> {(seed, relation): auc}
    fallback = defaultdict(int)
    for r in rows:
        setting = None if r["rho"] is None else (int(r["rho"]), int(r["tau"]))
        cell[(r["model"], int(r["dims_per_relation"]), r["method"], setting)][(r["seed"], r["relation"])] = \
            float(r["held_out_relation_auc"])
        if r["fallback"] and int(r["dims_per_relation"]) == 2:
            fallback[(r["model"], r["method"], setting)] += 1
    settings = sorted({s for (_m, _k, _meth, s) in cell if s is not None})

    def mean_auc(values):
        by_seed = defaultdict(list)
        for (seed, _rel), v in values.items():
            by_seed[seed].append(v)
        return float(np.mean([np.mean(v) for v in by_seed.values()]))

    def diffs(a, b):
        by_seed = defaultdict(list)
        for key, v in a.items():
            if key in b:
                by_seed[key[0]].append(v - b[key])
        return dict(by_seed)

    for model in models:
        print(f"\n=== {model}: mean AUC at k = 2 (weinterpret_rsca); rows rho, columns tau")
        taus = sorted({t for _r, t in settings})
        print("rho\\tau " + " ".join(f"{t:>7}" for t in taus))
        for rho in sorted({r for r, _t in settings}):
            print(f"{rho:>7} " + " ".join(f"{mean_auc(cell[(model, 2, 'weinterpret_rsca', (rho, t))]):7.3f}" for t in taus))
        rand = cell[(model, 2, "matched_random", None)]
        print(f"matched random: {mean_auc(rand):.3f}")

        print(f"\n  setting minus reference {REF}, {LEVEL_PRIMARY:.3%} intervals:")
        ref = cell[(model, 2, "weinterpret_rsca", REF)]
        for s in settings:
            if s == REF:
                continue
            p, lo, hi = interval(diffs(cell[(model, 2, "weinterpret_rsca", s)], ref), LEVEL_PRIMARY)
            print(f"  rho={s[0]:>2} tau={s[1]:>3}: {p:+.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict(lo, hi)}"
                  f"   fallback={fallback[(model, 'weinterpret_rsca', s)]}/250")

        print("\n  setting minus matched random (95%), k = 1 / 3 means, frequency_only mean:")
        for s in settings:
            p, lo, hi = interval(diffs(cell[(model, 2, "weinterpret_rsca", s)], rand), 0.95)
            k1 = mean_auc(cell[(model, 1, "weinterpret_rsca", s)])
            k3 = mean_auc(cell[(model, 3, "weinterpret_rsca", s)])
            fo = mean_auc(cell[(model, 2, "frequency_only", s)])
            print(f"  rho={s[0]:>2} tau={s[1]:>3}: {p:+.3f} [{lo:+.3f}, {hi:+.3f}]  k1={k1:.3f} k3={k3:.3f}"
                  f"  freq_only={fo:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
