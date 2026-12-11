"""Section 5.2, primary comparison: Tables 1 and 2 and the figures cited in the text.

    python -m analysis.relation_comparison

Reads results/relation_comparison/primary (one sub-directory per base model and
half of the ten splits). Differences are held-out relation AUC at k = 2, paired
within (split, relation); intervals are hierarchical percentile bootstraps
(10,000 resamples; splits, then relations within each drawn split).

* Table 1: the eight prespecified comparisons, Bonferroni-adjusted to 99.375%.
* Table 2: WeInterpret minus matched random selection in each space; a post hoc
  Bonferroni correction over these six cells gives 99.167% intervals.
* Text: antonym-label coverage, antonym labels minus random selection (95%), and
  the number of fallback selections.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from src.statistics import inference

AUC = "held_out_relation_auc"
BASES = ("all-mpnet-base-v2", "all-MiniLM-L6-v2")
ROOT = os.path.join("results", "relation_comparison", "primary")

PRIMARY = {
    "WI native - SPINE top words in SPINE": (("native", "weinterpret_rsca"), ("spine", "own_top_words")),
    "WI native - POLAR antonym labels in POLAR": (("native", "weinterpret_rsca"), ("polar", "own_antonym_axes")),
    "WI in SPINE - SPINE top words in SPINE": (("spine", "weinterpret_rsca"), ("spine", "own_top_words")),
    "WI in POLAR - POLAR antonym labels in POLAR": (("polar", "weinterpret_rsca"), ("polar", "own_antonym_axes")),
}
MARGIN = 0.02


def space_of(model: str) -> tuple[str, str]:
    return (model.split(":", 1)[0], model.split(":", 1)[1]) if ":" in model else ("native", model)


def load(root: str):
    rows, metas = [], []
    for sub in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(sub):
            continue
        if not os.path.exists(os.path.join(sub, "RUN_COMPLETE.json")):
            raise SystemExit(f"incomplete run: {sub}")
        rows += [json.loads(line) for line in open(os.path.join(sub, "per_relation_measurements.jsonl")) if line.strip()]
        for m in glob.glob(os.path.join(sub, "_shards", "*", "shard_meta.json")):
            meta = json.load(open(m))
            metas.append(meta.get("validity", meta))
    return rows, metas


def table(rows, k=2):
    """(base, split, relation) -> {(space, method): auc}"""
    out = defaultdict(dict)
    for r in rows:
        if int(r["dims_per_relation"]) != k or r.get(AUC) is None or np.isnan(float(r[AUC])):
            continue
        space, base = space_of(r["model"])
        out[(base, int(r["seed"]), r["relation"])][(space, r["method"])] = float(r[AUC])
    return out


def paired(tab, base, a, b):
    by_seed = defaultdict(list)
    for (bb, seed, _rel), cell in tab.items():
        if bb == base and a in cell and b in cell:
            by_seed[seed].append(cell[a] - cell[b])
    return dict(by_seed)


def interval(by_seed, level):
    iv = inference.hierarchical_bootstrap(by_seed, level=level, n_resamples=10_000, seed=0)
    return iv.point, iv.low, iv.high


def verdict(low, high):
    if low > 0:
        return "first is higher"
    if high < 0:
        return "second is higher"
    if -MARGIN <= low and high <= MARGIN:
        return "equivalent within 0.02"
    return "inconclusive"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)
    rows, metas = load(args.root)
    tab = table(rows)

    shared = defaultdict(lambda: defaultdict(set))
    for (base, seed, rel), cell in tab.items():
        for (space, _m) in cell:
            shared[(base, seed)][space].add(rel)
    same = all(len(set.intersection(*v.values())) == max(len(x) for x in v.values()) for v in shared.values())
    print(f"relations and pairs shared by all spaces within each base model and split: {same}\n")

    level = 1 - 0.05 / 8
    print(f"Table 1: primary comparisons, k = 2, {level:.3%} intervals (Bonferroni over 8)")
    for name, (a, b) in PRIMARY.items():
        cells = []
        for base in BASES:
            m, lo, hi = interval(paired(tab, base, a, b), level)
            cells.append(f"{base}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict(lo, hi)}")
        print(f"  {name:46s} " + " | ".join(cells))

    level = 1 - 0.05 / 6
    print(f"\nTable 2: WI minus matched random selection, k = 2, {level:.3%} intervals (post hoc Bonferroni over 6)")
    for space in ("native", "spine", "polar"):
        cells = []
        for base in BASES:
            m, lo, hi = interval(paired(tab, base, (space, "weinterpret_rsca"), (space, "matched_random")), level)
            cells.append(f"{base}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {space:7s} " + " | ".join(cells))

    print("\nPOLAR antonym labels minus matched random selection, k = 2, 95% intervals")
    for base in BASES:
        m, lo, hi = interval(paired(tab, base, ("polar", "own_antonym_axes"), ("polar", "matched_random")), 0.95)
        print(f"  {base}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    no_hit, n_rel, fallback, cells_total = defaultdict(list), defaultdict(int), defaultdict(int), 0
    for meta in metas:
        n = len(meta.get("relations", []))
        cells_total += n
        for method, info in (meta.get("own_labels") or {}).items():
            if method == "own_antonym_axes":
                space, base = space_of(meta["space"]["space"] + ":" + meta["space"]["base"]) if meta.get("space") else ("?", "?")
                no_hit[base].append(info["no_label_hit"]); n_rel[base] += n
        for method, count in (meta.get("fallback_relations") or {}).items():
            fallback[method] += count
    print("\nRelations with no matching path step in any POLAR antonym label:")
    for base in BASES:
        print(f"  {base}: {sum(no_hit[base])}/{n_rel[base]} = {sum(no_hit[base]) / max(1, n_rel[base]):.0%}")
    print(f"\nFallback (matched random) selections over {cells_total} model-space-split-relation cells:", dict(fallback))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
