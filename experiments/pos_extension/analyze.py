"""Appendix, extension beyond nouns: applies the estimands and decision rules fixed in
configs/pos_extension/design.yaml to the four parts' outputs. Prints; writes
results/pos_extension/analysis.json."""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import yaml

from experiments.pos_extension.run import DESIGN, OUT, write

MODELS = ("all-mpnet-base-v2", "all-MiniLM-L6-v2")


def holm(pvalues: dict) -> dict:
    keys = sorted(pvalues, key=pvalues.get)
    running, out = 0.0, {}
    for i, key in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - i) * pvalues[key]))
        out[key] = running
    return out


def stability_rows(root: str, k: int = 2) -> dict:
    from analysis.mapping_stability_analysis import load_records
    out = defaultdict(lambda: defaultdict(dict))
    for r in load_records(root):
        hp = r.get("hyperparameters", {})
        if hp.get("condition") != "primary" or int(hp.get("dims_per_relation", -1)) != k:
            continue
        if "chance_corrected" not in r.get("metrics", {}):
            continue
        out[r["embedding_model"]][r["method"]][int(r["seed"])] = r["metrics"]
    return out


def part_b(seed: int = 0, resamples: int = 10000) -> dict:
    from scipy.stats import mannwhitneyu
    arms = {arm: {k: stability_rows(os.path.join(OUT, f"mapping_stability_{name}"), k)
                  for k in (1, 2, 3)}
            for arm, name in (("N", "nouns"), ("X", "posx"))}
    rng = np.random.default_rng(seed)
    result, pvals = {}, {}
    for model in MODELS:
        n = arms["N"][2][model]["weinterpret_rsca"]
        x = arms["X"][2][model]["weinterpret_rsca"]
        a = np.array([n[s]["chance_corrected"] for s in sorted(n)])
        b = np.array([x[s]["chance_corrected"] for s in sorted(x)])
        boot = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(resamples)]
        pvals[model] = float(mannwhitneyu(b, a, alternative="two-sided").pvalue)

        def gap(arm):
            wi = arms[arm][2][model]["weinterpret_rsca"]
            fr = arms[arm][2][model]["frequency_only"]
            return np.array([wi[s]["chance_corrected"] - fr[s]["chance_corrected"]
                             for s in sorted(set(wi) & set(fr))])
        gn, gx = gap("N"), gap("X")
        gap_boot = [rng.choice(gx, len(gx)).mean() - rng.choice(gn, len(gn)).mean()
                    for _ in range(resamples)]
        secondary_k = {}
        for k in (1, 3):
            nk = arms["N"][k][model]["weinterpret_rsca"]
            xk = arms["X"][k][model]["weinterpret_rsca"]
            secondary_k[k] = {"N": float(np.mean([v["chance_corrected"] for v in nk.values()])),
                              "X": float(np.mean([v["chance_corrected"] for v in xk.values()]))}
        result[model] = {
            "n_replicates": {"N": len(a), "X": len(b)},
            "mean": {"N": float(a.mean()), "X": float(b.mean())},
            "difference": float(b.mean() - a.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": pvals[model],
            "shared_relations": {arm: float(np.mean([v["n_shared"] for v in
                                     arms[arm][2][model]["weinterpret_rsca"].values()]))
                                 for arm in ("N", "X")},
            "gap_vs_frequency": {"N": float(gn.mean()), "X": float(gx.mean()),
                                 "difference": float(gx.mean() - gn.mean()),
                                 "ci": [float(np.percentile(gap_boot, 2.5)),
                                        float(np.percentile(gap_boot, 97.5))]},
            "secondary_k": secondary_k,
        }
    for model, p in holm(pvals).items():
        result[model]["p_holm"] = p
    return result


def part_c() -> dict:
    from analysis.method_comparison_analysis import BASELINES, load_relations, paired_by_seed
    from src.runs.registry import load_config
    from src.statistics.plan import AnalysisPlan
    plan = AnalysisPlan.from_config(load_config("pos_extension/relation_comparison_nouns.yaml"))
    out, pvals = {}, {}
    rng = np.random.default_rng(0)
    for arm, name in (("N", "nouns"), ("X", "posx")):
        rows = load_relations(os.path.join(OUT, f"relation_comparison_{name}"))
        for model in MODELS:
            for baseline in BASELINES:
                grouped = paired_by_seed(rows, model, baseline)
                seed_means = [float(np.mean(v)) for _s, v in sorted(grouped.items())]
                ci = plan.hierarchical_interval(grouped, seed=0)
                out[(arm, model, baseline)] = {
                    "seed_means": seed_means, "mean": float(np.mean(seed_means)),
                    "ci": [float(ci.low), float(ci.high)], "n_seeds": len(seed_means)}
    table = {}
    for model in MODELS:
        for baseline in BASELINES:
            n, x = out[("N", model, baseline)], out[("X", model, baseline)]
            sn, sx = np.array(n["seed_means"]), np.array(x["seed_means"])
            boot = [rng.choice(sx, len(sx)).mean() - rng.choice(sn, len(sn)).mean() for _ in range(10000)]
            table[f"{model}|{baseline}"] = {"N": n, "X": x, "difference": float(sx.mean() - sn.mean()),
                                            "difference_ci": [float(np.percentile(boot, 2.5)),
                                                              float(np.percentile(boot, 97.5))]}
    return table


def part_d(expected: dict) -> dict:
    gate = json.load(open(os.path.join(OUT, "gate.json"), encoding="utf-8"))
    summary = {}
    for arm in ("N", "X"):
        passes = defaultdict(lambda: defaultdict(list))
        for row in gate[arm]["results"].values():
            if row["passes"]:
                passes[row["model"]][row["dataset"]].append(row["class"])
        summary[arm] = {m: {d: sorted(c) for d, c in v.items()} for m, v in passes.items()}
        summary[f"{arm}_total"] = sum(len(c) for v in passes.values() for c in v.values())
        summary[f"{arm}_rows"] = gate[arm]["results"]
    reproduced = all(sorted(summary["N"].get(m, {}).get(d, [])) == sorted(cls)
                     for m, by in expected.items() for d, cls in by.items())
    summary["N_reproduces_experiment_6"] = reproduced
    return summary


def main() -> int:
    design = yaml.safe_load(open(DESIGN, encoding="utf-8"))
    rules = {}
    cov = json.load(open(os.path.join(OUT, "coverage.json"), encoding="utf-8"))
    b, c = part_b(), part_c()
    d = part_d(design["parts"]["D_mappability_gate"]["expected_N_pass"])

    emotion = {k: v for k, v in cov.items() if k.startswith("emotion|")}
    rules["coverage_resolved"] = all(v["X"]["noun_plus_derived"] > 0 for v in emotion.values())
    rules["stability_not_harmed"] = all(b[m]["ci"][0] > -0.05 for m in MODELS)
    rules["stability_improved"] = all(b[m]["ci"][0] > 0 for m in MODELS)
    rules["mappability_improved"] = d["X_total"] > d["N_total"]
    rules["scope_failure_resolved"] = any(
        len(d["X"].get(m, {}).get("emotion", [])) == 6 or len(d["X"].get(m, {}).get("ag_news", [])) >= 3
        for m in MODELS)
    rules["control_arm_valid"] = d["N_reproduces_experiment_6"]

    print("PART A - concept coverage (noun names | noun + derived names)")
    for key, row in cov.items():
        print(f"  {key:22s} N {row['N']['noun_names']:.2f} | {row['N']['noun_plus_derived']:.2f}   "
              f"X {row['X']['noun_names']:.2f} | {row['X']['noun_plus_derived']:.2f}")
    print("\nPART B - WeInterpret chance-corrected top-2 agreement (PRIMARY)")
    for m in MODELS:
        r = b[m]
        print(f"  {m:20s} N {r['mean']['N']:.3f}  X {r['mean']['X']:.3f}  X-N {r['difference']:+.3f} "
              f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  p_holm {r['p_holm']:.3f}  "
              f"shared rel N {r['shared_relations']['N']:.0f} X {r['shared_relations']['X']:.0f}  "
              f"gap vs freq N {r['gap_vs_frequency']['N']:+.3f} X {r['gap_vs_frequency']['X']:+.3f}")
    print("\nPART C - held-out AUC, WeInterpret minus baseline (seed-mean estimand)")
    for key, r in c.items():
        print(f"  {key:45s} N {r['N']['mean']:+.4f} [{r['N']['ci'][0]:+.4f},{r['N']['ci'][1]:+.4f}]  "
              f"X {r['X']['mean']:+.4f} [{r['X']['ci'][0]:+.4f},{r['X']['ci'][1]:+.4f}]  "
              f"X-N {r['difference']:+.4f} [{r['difference_ci'][0]:+.4f},{r['difference_ci'][1]:+.4f}]")
    print("\nPART D - mappability gate passes")
    for arm in ("N", "X"):
        print(f"  {arm}: total {d[f'{arm}_total']}  {d[arm]}")
    print(f"  N reproduces Experiment 6: {d['N_reproduces_experiment_6']}")
    print("\nDECISION RULES", json.dumps(rules, indent=2))
    write("analysis.json", {"B": b, "C": c, "D": {k: v for k, v in d.items() if not k.endswith("_rows")},
                            "rules": rules})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
