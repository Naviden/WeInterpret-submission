"""Development-only calibration (Section 4): the grid mappings.

The pipeline is that of scripts/build_mapping.py: all unordered pairs of the seed words, the legacy
WordNet path (src.WN_functions.path_between_words_fallback), the top-rho%
coordinates of each pair's absolute difference (src.functions.get_top_n_perc),
(relation, coordinate) counts, relations whose largest count exceeds tau, row-max
normalisation, RCA/RSCA, the 10,000 relations of largest RSCA variance, and the
relations within delta of each coordinate's maximum.

Counting is vectorised (pair x relation incidence times pair x coordinate
indicator) instead of the original per-pair dictionary loop; rows keep the
order in which relations first occur, as in the original. `--validate` rebuilds
shipped mapping files to check the equivalence.

    python scripts/calibration_dev/grid.py --validate
    python scripts/calibration_dev/grid.py            # -> results/calibration_dev/mappings/
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import time

import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import src.WN_functions as fnwn  # noqa: E402
import src.functions as fn  # noqa: E402

OUT = os.path.join(ROOT, "results", "calibration_dev")


def encode_words(words: list[str], model_name: str) -> np.ndarray:
    """One vector per word, encoded in isolation as in the mapping pipeline."""
    if model_name == "bhadresh-savani/roberta-base-emotion":
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(words), 64):
                enc = tok(words[start:start + 64], return_tensors="pt", truncation=True, padding=True)
                out.append(model(**enc).last_hidden_state[:, 0, :].numpy())
        return np.concatenate(out).astype(np.float64)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    return np.asarray(model.encode(words, batch_size=64, show_progress_bar=False), dtype=np.float64)


def word_paths(words: list[str]) -> tuple[list[tuple[int, int]], list[list[str]], int]:
    """Pairs in the order of the seed list, with their legacy WordNet paths."""
    pairs, paths, missing = [], [], 0
    for (i, w1), (j, w2) in itertools.combinations(enumerate(words), 2):
        try:
            path = fnwn.path_between_words_fallback(w1, w2)
        except Exception:
            path = None
        if not path:
            missing += 1
            continue
        pairs.append((i, j))
        paths.append(path)
    return pairs, paths, missing


def incidence(paths: list[list[str]]) -> tuple[sp.csr_matrix, list[tuple[str, str]]]:
    """Pair x relation counts; relations indexed in order of first occurrence."""
    index: dict[tuple[str, str], int] = {}
    rows, cols = [], []
    for r, path in enumerate(paths):
        for pair in fn.overlapping_pairs(path):
            key = tuple(sorted(pair))
            if key not in index:
                index[key] = len(index)
            rows.append(r)
            cols.append(index[key])
    data = np.ones(len(rows), dtype=np.float64)
    a = sp.csr_matrix((data, (rows, cols)), shape=(len(paths), len(index)))
    return a, list(index)


def top_indicator(diff: np.ndarray, rho: float) -> np.ndarray:
    """fn.get_top_n_perc applied row-wise: entries >= the (100 - rho)th percentile."""
    threshold = np.percentile(diff, 100 - rho, axis=1, keepdims=True)
    return diff >= threshold


def count_matrices(pairs, a, vectors, rhos, chunk=20000) -> dict[float, np.ndarray]:
    """Relation x coordinate counts for every rho, in one pass over the pairs."""
    left = np.array([i for i, _ in pairs])
    right = np.array([j for _, j in pairs])
    out = {rho: np.zeros((a.shape[1], vectors.shape[1])) for rho in rhos}
    at = a.T.tocsr()
    for start in range(0, len(pairs), chunk):
        sl = slice(start, start + chunk)
        diff = np.abs(vectors[left[sl]] - vectors[right[sl]])
        block = at[:, sl]
        for rho in rhos:
            out[rho] += block @ top_indicator(diff, rho).astype(np.float64)
    return out


def mapping_from_counts(counts: np.ndarray, relations, tau, delta) -> pd.DataFrame:
    """Steps 4-5 of the pipeline, with the code of the original scripts."""
    present = counts.sum(axis=0) > 0                       # coordinates that ever occur
    cols = [k + 1 for k in np.flatnonzero(present)]        # 1-based labels, as in the files
    frame = pd.DataFrame(counts[:, present].astype(int), columns=cols)
    frame.insert(0, "level_1", [b for _, b in relations])
    frame.insert(0, "level_0", [a for a, _ in relations])
    frame = frame[frame[cols].sum(axis=1) > 0].reset_index(drop=True)
    if tau is not None:
        frame = fn.filter_rows(frame, tau)
    sf = frame.drop(columns=["level_0", "level_1"])
    sf = sf.div(sf.max(axis=1), axis=0)
    sf = sf[~(sf.sum(axis=1) == 0)]
    rca = sf.div(sf.sum(axis=1), axis=0) / (sf.sum(axis=0) / sf.sum().sum())
    rsca = (rca - 1) / (rca + 1)
    rsca.insert(0, "level_1", frame["level_1"])
    rsca.insert(0, "level_0", frame["level_0"])
    _rows, variances = fn.filter_high_variance_rows(rsca, threshold=0.5)
    rsca = fn.create_max_variance_dataset(rsca, variances, top_n=10000)
    return fn.find_top_levels_by_column(rsca, threshold=delta)


def assignments(mapping: pd.DataFrame) -> set[tuple[str, str, int]]:
    out = set()
    for a, b, flagged in zip(mapping["level_0"], mapping["level_1"], mapping["flagged_columns"]):
        for d in str(flagged).split(", "):
            out.add((str(a), str(b), int(d)))
    return out


def build(words, model_name, grid, cache_dir) -> dict[tuple, pd.DataFrame]:
    os.makedirs(cache_dir, exist_ok=True)
    path_file = os.path.join(cache_dir, "paths.pkl")
    if os.path.exists(path_file):
        pairs, paths, missing = pickle.load(open(path_file, "rb"))
    else:
        started = time.time()
        pairs, paths, missing = word_paths(words)
        pickle.dump((pairs, paths, missing), open(path_file, "wb"))
        print(f"  paths: {len(pairs)} pairs ({missing} without path) in {time.time() - started:.0f}s", flush=True)
    a, relations = incidence(paths)
    vectors = encode_words(words, model_name)
    rhos = sorted({g[0] for g in grid})
    counts = count_matrices(pairs, a, vectors, rhos)
    return {(rho, tau, delta): mapping_from_counts(counts[rho], relations, tau, delta)
            for rho, tau, delta in grid}


def validate() -> int:
    """Rebuild shipped 20 Newsgroups mapping files at (5, 100, 0.01) and compare."""
    words = pickle.load(open(os.path.join(ROOT, "data", "seed_words", "list_all_words_for_20N.pkl"), "rb"))
    report = {}
    for model_name in ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]:
        shipped = pd.read_csv(os.path.join(ROOT, "data", "mappings", "20NG",
                                           f"peculiar_df_{model_name}_20NG.csv"), keep_default_na=False)
        rebuilt = build(words, model_name, [(5, 100, 0.01)], os.path.join(OUT, "cache", "20NG"))[(5, 100, 0.01)]
        s, r = assignments(shipped), assignments(rebuilt)
        report[model_name] = {"shipped": len(s), "rebuilt": len(r), "common": len(s & r),
                              "jaccard": len(s & r) / len(s | r)}
        print(model_name, report[model_name], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(report, open(os.path.join(OUT, "builder_validation.json"), "w"), indent=2)
    return 0


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "calibration_dev.yaml"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args(argv)
    if args.validate:
        return validate()
    cfg = yaml.safe_load(open(args.config))
    words = pickle.load(open(os.path.join(ROOT, cfg["seed_words"]), "rb"))
    grid = list(itertools.product(cfg["grid"]["rho"], cfg["grid"]["tau"], cfg["grid"]["delta"]))
    for model_name in args.models or cfg["models"]:
        short = model_name.split("/")[-1]
        out_dir = os.path.join(OUT, "mappings", short)
        os.makedirs(out_dir, exist_ok=True)
        started = time.time()
        maps = build(words, model_name, grid, os.path.join(OUT, "cache", "emotion"))
        for (rho, tau, delta), mapping in maps.items():
            mapping.to_csv(os.path.join(out_dir, f"{short}_{rho}_{tau}_{delta}.csv"), index=False)
        print(f"{model_name}: {len(maps)} mappings in {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
