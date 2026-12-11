"""Appendix: held-out relation recovery of native WeInterpret across rho and tau.

Uses the design of the Section 5.2 comparison (configs/relation_comparison_primary.yaml):
the same vocabulary, ten splits, method-independent relations, positives and
matched negatives, discovery-only selection of k dimensions and the held-out
relation AUC. Only WeInterpret's top-percent (rho) and count threshold (tau)
vary. Relation selection does not depend on either, so every setting is scored
on identical relations and pairs.

Counts are accumulated with a sparse product (pair x relation incidence times
pair x dimension indicator) instead of core.build_frequency_matrix's loop; the
normalisation follows src.weinterpret.rsca (row maximum, RCA, RSCA) and the
scores follow src.evaluation.own_labels.orientation_free_rsca and
orientation_free_frequency. The (5, 100) cell must reproduce the Section 5.2
native rows; experiments/relation_grid/validate.py checks this.

    python -m experiments.relation_grid.run --models all-MiniLM-L6-v2 --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import yaml

from experiments.relation_comparison.run import build_inputs, build_model, eligible_relations
from src.data.holdout import assert_disjoint, split_vocabulary
from src.evaluation import own_labels as ol
from src.evaluation import relation_discrimination as rd
from src.evaluation import relation_pairs as rf
from src.runs.registry import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _Quiet:
    def note(self, *_a, **_k):
        pass


class _NoMapping:
    covered_dims = ()


def incidence(paths):
    """Pair x relation counts; relations as sorted tuples, in order of first occurrence."""
    index, rows, cols = {}, [], []
    for r, path in enumerate(paths):
        for i in range(len(path) - 1):
            key = tuple(sorted((path[i], path[i + 1])))
            if key not in index:
                index[key] = len(index)
            rows.append(r)
            cols.append(index[key])
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(paths), len(index)))
    return a, list(index)


def counts_by_rho(a, differences, rhos, chunk=20000):
    """Relation x dimension counts for each rho (core.top_percent_dims semantics)."""
    at = a.T.tocsr()
    out = {rho: np.zeros((a.shape[1], differences.shape[1])) for rho in rhos}
    for start in range(0, differences.shape[0], chunk):
        block = differences[start:start + chunk]
        sub = at[:, start:start + chunk]
        for rho in rhos:
            flagged = block >= np.percentile(block, 100 - rho, axis=1, keepdims=True)
            out[rho] += sub @ flagged.astype(np.float64)
    return out


def scores(counts, keys, relations, tau, n_dims):
    """weinterpret_rsca and frequency_only score vectors for the selected relations."""
    present = np.flatnonzero(counts.sum(axis=0) > 0)       # columns of the count frame
    keep = np.flatnonzero(counts.max(axis=1) > tau)          # filter_by_min_count (strict >)
    sub = counts[np.ix_(keep, present)]
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = sub / sub.max(axis=1, keepdims=True)
        assert not (np.nansum(scaled, axis=1) == 0).any()   # kept rows have a positive maximum
        rca = (scaled / scaled.sum(axis=1, keepdims=True)) / (scaled.sum(axis=0) / scaled.sum())
        rsca = (rca - 1) / (rca + 1)
    row_of = {keys[i]: n for n, i in enumerate(keep)}
    wi, freq = {}, {}
    for relation in relations:
        n = row_of.get(tuple(sorted(relation)))
        if n is None:
            continue
        v = np.zeros(n_dims)
        v[present] = np.where(np.isfinite(rsca[n]), rsca[n], 0.0)
        wi[relation] = v
        f = np.zeros(n_dims)
        f[present] = sub[n]
        freq[relation] = f
    return {"weinterpret_rsca": wi, "frequency_only": freq}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "relation_grid.yaml"))
    parser.add_argument("--models", default=None)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--results", default=os.path.join("results", "relation_grid"))
    args = parser.parse_args(argv)
    grid_cfg = yaml.safe_load(open(args.config))
    cfg = load_config(grid_cfg["base_config"])
    models = args.models.split(",") if args.models else grid_cfg["models"]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else grid_cfg["seeds"]
    rhos, taus = grid_cfg["grid"]["rho"], grid_cfg["grid"]["tau"]
    k_values = grid_cfg["dims_per_relation"]
    words, senses, _wi = build_inputs(cfg)
    os.makedirs(args.results, exist_ok=True)

    for model_spec in models:
        for seed in seeds:
            out_path = os.path.join(args.results, f"{model_spec}__seed{seed}.jsonl")
            if os.path.exists(out_path):
                print(f"[done earlier] {out_path}", flush=True)
                continue
            started = time.time()
            split = split_vocabulary(words, seed=seed, discovery_fraction=cfg.get("discovery_fraction", 0.6))
            assert_disjoint(split)
            model = build_model(model_spec, words, seed, cfg.get("synthetic_dims", 64),
                                spaces=cfg.get("transformed_spaces"))
            n_dims = model.n_dims
            pairs = split.discovery_pairs()
            kept = []
            for a, b in pairs:
                try:
                    path = senses.path(a, b)
                except Exception:
                    path = None
                if path:
                    kept.append((a, b, list(path)))
            left = model.encode([a for a, _, _ in kept])
            right = model.encode([b for _, b, _ in kept])
            finite = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
            kept = [row for row, ok in zip(kept, finite) if ok]
            differences = np.abs(left[finite] - right[finite])
            inc, keys = incidence([p for _, _, p in kept])
            counts = counts_by_rho(inc, differences, rhos)

            evaluation = rf.build_evaluation_pairs(split.evaluation_pairs(), senses,
                                                   getattr(model, "covariate_model", model))
            cfg["_pair_key"] = getattr(model, "pair_key", model.name)
            cfg["_discovery_step_counts"] = ol.discovery_step_counts(pairs, senses)
            selected, _diag, _n, _avail = eligible_relations(cfg, _NoMapping(), evaluation, seed, _Quiet(),
                                                             model.name)
            relations = [r for r, _, _, _, _ in selected]
            scale = rd.discovery_scale(model, pairs[:4000], n_dims, seed=seed)
            null = rd.matched_random_scores(relations, n_dims, seed)

            rows = []
            for rho in rhos:
                for tau in taus:
                    matrices = scores(counts[rho], keys, relations, tau, n_dims)
                    for method, table in matrices.items():
                        missing = {r for r in relations if r not in table}
                        for r in missing:
                            table[r] = null[r]
                        for k in k_values:
                            for relation, positives, negatives, _report, _score in selected:
                                dims = rd.select_dimensions(table[relation], k)
                                pos = rd.pair_scores(positives, model, dims, scale)
                                neg = rd.pair_scores(negatives, model, dims, scale)
                                rows.append({"model": model.name, "seed": seed, "rho": rho, "tau": tau,
                                             "method": method, "dims_per_relation": k,
                                             "relation": "|".join(relation), "dimensions": dims,
                                             "fallback": relation in missing,
                                             "held_out_relation_auc": rd.auc(pos, neg)})
            for relation, positives, negatives, _report, _score in selected:
                dims = rd.select_dimensions(null[relation], 2)
                rows.append({"model": model.name, "seed": seed, "rho": None, "tau": None,
                             "method": "matched_random", "dims_per_relation": 2,
                             "relation": "|".join(relation), "dimensions": dims, "fallback": False,
                             "held_out_relation_auc": rd.auc(rd.pair_scores(positives, model, dims, scale),
                                                             rd.pair_scores(negatives, model, dims, scale))})
            with open(out_path + ".tmp", "w") as fh:
                for row in rows:
                    fh.write(json.dumps(row, default=int) + "\n")
            os.replace(out_path + ".tmp", out_path)
            print(f"[done] {model_spec} seed={seed} relations={len(relations)} "
                  f"pairs={len(kept)} {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
