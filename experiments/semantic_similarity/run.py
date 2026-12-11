"""Task 4: STS-B under dimension tuning (Section 5.5, Table 6).

Flags, for each sentence pair, the dimensions associated with its words through
the WeInterpret mapping, boosts them and dampens the rest, and correlates the
cosine of the tuned embeddings with the human similarity score. (b, d) is
selected on the development split by Spearman correlation and the full test
split is scored once. The null uses a random dimension set of the same size per
pair under the identical selection procedure.

    python -m experiments.semantic_similarity.run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "configs", "semantic_similarity.yaml")
OUT_DIR = os.path.join(ROOT, "results", "semantic_similarity")
TOKEN = re.compile(r"\b\w+\b")
VERSION = "20NG"          # seed-word source of the mapping; part of the recorded seeds


def sha256_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def seed_for(*parts) -> int:
    return int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:16], 16)


# -- inputs -----------------------------------------------------------------

def load_split(cfg: dict, split: str) -> tuple[list[str], list[str], np.ndarray]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    spec = cfg["dataset"]
    path = hf_hub_download(spec["hf_id"], spec["files"][split], repo_type="dataset",
                           revision=spec["revision"])
    table = pq.read_table(path)
    gold = np.asarray(table.column("similarity_score").to_pylist(), dtype=np.float64)
    return (table.column("sentence1").to_pylist(), table.column("sentence2").to_pylist(),
            gold / float(spec["gold_scale"]))


def load_stopwords(cfg: dict) -> set[str]:
    return set(json.load(open(os.path.join(ROOT, cfg["flagging"]["stopwords"]), encoding="utf-8")))


def mapping_path(cfg: dict, model: str) -> str:
    return os.path.join(ROOT, cfg["mapping"]["dir"], cfg["mapping"]["file"].format(model=model.split("/")[-1]))


def load_mapping(cfg: dict, model: str, n_dims: int) -> tuple[list[str], np.ndarray]:
    """Sense descriptors and the 0-based coordinates each is assigned to."""
    import pandas as pd
    df = pd.read_csv(mapping_path(cfg, model), usecols=["level_0", "level_1", "flagged_columns"],
                     keep_default_na=False)
    interpretations = list(pd.unique(df[["level_0", "level_1"]].values.ravel()))
    index = {name: i for i, name in enumerate(interpretations)}
    interp2dim = np.zeros((len(interpretations), n_dims), dtype=bool)
    for _, row in df.iterrows():
        dims = [int(x.strip()) - 1 for x in str(row["flagged_columns"]).split(",")
                if x.strip().isdigit()]                      # 1-based labels -> coordinates
        dims = [d for d in dims if 0 <= d < n_dims]
        for key in (str(row["level_0"]), str(row["level_1"])):
            if key in index:
                interp2dim[index[key], dims] = True
    return interpretations, interp2dim


# -- flagging ---------------------------------------------------------------

def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


def sentence_dim_masks(sentences, token_index, token_dims, stopwords, n_dims) -> np.ndarray:
    """N x n_dims: the coordinates each sentence flags (union over its tokens)."""
    masks = np.zeros((len(sentences), n_dims), dtype=bool)
    for i, sentence in enumerate(sentences):
        for token in (t for t in TOKEN.findall(sentence.lower()) if t not in stopwords):
            masks[i] |= token_dims[token_index[token]]
    return masks


def token_dimension_table(token_embeddings, interp_embeddings, interp2dim, threshold, chunk=512):
    """For each token, the union of the coordinates of every sense it matches."""
    out = np.zeros((token_embeddings.shape[0], interp2dim.shape[1]), dtype=bool)
    for start in range(0, token_embeddings.shape[0], chunk):
        matched = token_embeddings[start:start + chunk] @ interp_embeddings.T >= threshold
        out[start:start + chunk] = matched @ interp2dim
    return out


# -- scoring ----------------------------------------------------------------

def tuned_cosine(emb1, emb2, masks, boost, dampen) -> np.ndarray:
    weights = np.where(masks, boost, dampen)
    a, b = emb1 * weights, emb2 * weights
    return np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def correlations(cosines, gold) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr
    return float(pearsonr(cosines, gold)[0]), float(spearmanr(cosines, gold)[0])


def grid_cells(cfg: dict) -> list[tuple[float, float]]:
    return [(float(b), float(d)) for b in cfg["grid"]["boost"] for d in cfg["grid"]["dampen"]]


def select_cell(scored: dict) -> tuple[float, float]:
    """Best setting; ties go to the identity, then to the smallest change."""
    def rank(cell):
        boost, dampen = cell
        return (-scored[cell], not (boost == 1.0 and dampen == 1.0), abs(boost - 1.0) + abs(1.0 - dampen))
    return min(scored, key=rank)


def paired_bootstrap(base, tuned, gold, resamples, seed) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(gold)
    deltas_p, deltas_s = [], []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        p0, s0 = correlations(base[idx], gold[idx])
        p1, s1 = correlations(tuned[idx], gold[idx])
        deltas_p.append(p1 - p0)
        deltas_s.append(s1 - s0)
    return {"pearson_ci": [float(np.percentile(deltas_p, 2.5)), float(np.percentile(deltas_p, 97.5))],
            "spearman_ci": [float(np.percentile(deltas_s, 2.5)), float(np.percentile(deltas_s, 97.5))]}


def random_masks(counts: np.ndarray, n_dims: int, seed: int) -> np.ndarray:
    """Per pair, a uniformly random set of coordinates of the given size."""
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((len(counts), n_dims)), axis=1)
    masks = np.zeros((len(counts), n_dims), dtype=bool)
    for i, k in enumerate(counts):
        if k:
            masks[i, order[i, :k]] = True
    return masks


# -- one model ----------------------------------------------------------------

def run_model(model_name: str, cfg: dict) -> dict[str, Any]:
    from joblib import Parallel, delayed
    from sentence_transformers import SentenceTransformer

    started = time.time()
    stopwords = load_stopwords(cfg)
    splits = {name: load_split(cfg, name) for name in ("dev", "test")}
    encoder = SentenceTransformer(model_name, revision=cfg["models"][model_name])
    all_tokens: set[str] = set()
    for s1, s2, _gold in splits.values():
        for sentence in s1 + s2:
            all_tokens.update(t for t in TOKEN.findall(sentence.lower()) if t not in stopwords)
    tokens = sorted(all_tokens)
    token_index = {t: i for i, t in enumerate(tokens)}
    token_embeddings = normalize(np.asarray(encoder.encode(tokens, show_progress_bar=False), dtype=np.float64))
    n_dims = token_embeddings.shape[1]

    interpretations, interp2dim = load_mapping(cfg, model_name, n_dims)
    interp_embeddings = normalize(np.asarray(encoder.encode(interpretations, show_progress_bar=False),
                                             dtype=np.float64))
    token_dims = token_dimension_table(token_embeddings, interp_embeddings, interp2dim,
                                       float(cfg["flagging"]["similarity_threshold"]))
    embeddings, masks, golds = {}, {}, {}
    for name, (s1, s2, gold) in splits.items():
        embeddings[name] = (np.asarray(encoder.encode(s1, show_progress_bar=False), dtype=np.float64),
                            np.asarray(encoder.encode(s2, show_progress_bar=False), dtype=np.float64))
        masks[name] = (sentence_dim_masks(s1, token_index, token_dims, stopwords, n_dims)
                       | sentence_dim_masks(s2, token_index, token_dims, stopwords, n_dims))
        golds[name] = gold

    def original(split):
        e1, e2 = embeddings[split]
        return np.einsum("ij,ij->i", e1, e2) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) + 1e-8)

    cells = grid_cells(cfg)
    goldt, golddev = golds["test"], golds["dev"]
    baset = original("test")
    base_pt, base_st = correlations(baset, goldt)
    scored_dev = {cell: correlations(tuned_cosine(*embeddings["dev"], masks["dev"], *cell), golddev)[1]
                  for cell in cells}
    chosen = select_cell(scored_dev)
    tuned_test = tuned_cosine(*embeddings["test"], masks["test"], *chosen)
    pear, spear = correlations(tuned_test, goldt)
    out: dict[str, Any] = {
        "model": model_name, "n_dims": n_dims, "n_pairs": {k: len(v) for k, v in golds.items()},
        "n_tokens_encoded": len(tokens), "n_interpretations": len(interpretations),
        "mean_flagged_dims": {k: float(v.sum(axis=1).mean()) for k, v in masks.items()},
        "tuned": {"selected_cell": list(chosen), "selected_is_identity": chosen == (1.0, 1.0),
                  "dev_spearman_at_cell": scored_dev[chosen],
                  "original": {"pearson": base_pt, "spearman": base_st},
                  "tuned": {"pearson": pear, "spearman": spear},
                  "pearson_delta": pear - base_pt, "spearman_delta": spear - base_st,
                  **paired_bootstrap(baset, tuned_test, goldt, int(cfg["statistics"]["bootstrap_resamples"]),
                                     seed_for("table1_boot", model_name, VERSION))}}

    counts_dev, counts_test = masks["dev"].sum(axis=1), masks["test"].sum(axis=1)
    e1d, e2d = embeddings["dev"]
    e1, e2 = embeddings["test"]

    def one_draw(draw: int) -> dict[str, float]:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            seed = seed_for("table1_null", model_name, VERSION, draw)
            md, mt = random_masks(counts_dev, n_dims, seed), random_masks(counts_test, n_dims, seed + 1)
            pick = select_cell({cell: correlations(tuned_cosine(e1d, e2d, md, *cell), golddev)[1]
                                for cell in cells})
            p, s = correlations(tuned_cosine(e1, e2, mt, *pick), goldt)
            return {"pearson": p - base_pt, "spearman": s - base_st}

    n_draws = int(cfg["null"]["n_draws"])
    draws = Parallel(n_jobs=-1)(delayed(one_draw)(i) for i in range(n_draws))
    s = np.array([d["spearman"] for d in draws])
    p = np.array([d["pearson"] for d in draws])
    out["random_dimension_null"] = {
        "n_draws": n_draws,
        "spearman_delta": {"mean": float(s.mean()), "p2_5": float(np.percentile(s, 2.5)),
                           "p97_5": float(np.percentile(s, 97.5))},
        "pearson_delta": {"mean": float(p.mean()), "p2_5": float(np.percentile(p, 2.5)),
                          "p97_5": float(np.percentile(p, 97.5))},
        "p_value_spearman": float((1 + (s >= out["tuned"]["spearman_delta"]).sum()) / (1 + n_draws)),
        "p_value_pearson": float((1 + (p >= out["tuned"]["pearson_delta"]).sum()) / (1 + n_draws)),
    }
    out["provenance"] = {"mapping_csv_sha256": sha256_file(mapping_path(cfg, model_name)),
                         "model_revision": cfg["models"][model_name],
                         "seconds": round(time.time() - started, 1)}
    return out


def load_config(path: str) -> dict:
    import yaml
    return yaml.safe_load(open(path, encoding="utf-8"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    for model_name in cfg["models"]:
        target = os.path.join(args.out, f"{model_name.replace('/', '--')}.json")
        if os.path.exists(target):
            print(f"[done earlier] {model_name}")
            continue
        result = run_model(model_name, cfg)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True, default=float)
        print(f"[done] {model_name:28s} dSpearman={result['tuned']['spearman_delta']:+.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
