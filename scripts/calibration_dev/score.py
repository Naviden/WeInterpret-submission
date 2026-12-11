"""Development-only calibration (Section 4): score every grid mapping on STSBenchmark pairs.

For each model, grid mapping, split and (boost, dampen) setting: tokens of both
sentences (stop words removed) flag the coordinates of every sense descriptor
whose cosine similarity with them is at least 0.7; flagged coordinates of the
two sentence embeddings are multiplied by the boost and the others by the
dampen, and the Pearson and Spearman correlations of the tuned cosines with the
gold scores are compared with the untuned embeddings. This is the procedure of
scripts/calibration/evaluate_grid_stsb.py, vectorised.

    python scripts/calibration_dev/score.py          # -> results/calibration_dev/grid_scores.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _original_stop_words() -> set[str]:
    """The inline stop-word set of scripts/calibration/evaluate_grid_stsb.py."""
    import ast
    tree = ast.parse(open(os.path.join(ROOT, "scripts", "calibration", "evaluate_grid_stsb.py")).read())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "stop_words")
    return ast.literal_eval(node.value)


stop_words = _original_stop_words()


def simple_tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

OUT = os.path.join(ROOT, "results", "calibration_dev")


def load_split(cfg, split):
    from huggingface_hub import hf_hub_download
    name, part = {"dev_all": ("dev", None), "dev_first100": ("dev", 100), "test_first100": ("test", 100)}[split]
    path = hf_hub_download(cfg["data"]["hf_id"], f"en/{name}-00000-of-00001.parquet", repo_type="dataset",
                           revision=cfg["data"]["revision"])
    df = pd.read_parquet(path)
    if part:
        df = df.iloc[:part]
    return df["sentence1"].tolist(), df["sentence2"].tolist(), df["similarity_score"].to_numpy() / cfg["data"]["gold_scale"]


def encoder(model_name):
    if model_name == "bhadresh-savani/roberta-base-emotion":
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).eval()

        def encode(texts):
            out = []
            with torch.no_grad():
                for s in range(0, len(texts), 64):
                    enc = tok(texts[s:s + 64], return_tensors="pt", truncation=True, padding=True)
                    out.append(model(**enc).last_hidden_state[:, 0, :].numpy())
            return np.concatenate(out).astype(np.float64)
        return encode
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    return lambda texts: np.asarray(model.encode(texts, batch_size=64, show_progress_bar=False), dtype=np.float64)


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def interp_dims(mapping: pd.DataFrame, n_dims: int):
    names = list(pd.unique(mapping[["level_0", "level_1"]].values.ravel()))
    index = {str(n): i for i, n in enumerate(names)}
    table = np.zeros((len(names), n_dims), dtype=bool)
    for a, b, flagged in zip(mapping["level_0"], mapping["level_1"], mapping["flagged_columns"]):
        dims = [int(x.strip()) - 1 for x in str(flagged).split(",") if x.strip().isdigit()]
        dims = [d for d in dims if 0 <= d < n_dims]
        for key in (str(a), str(b)):
            table[index[key], dims] = True
    return [str(n) for n in names], table


def tuned_cos(e1, e2, mask, boost, dampen):
    w = np.where(mask, boost, dampen)
    a, b = e1 * w, e2 * w
    return np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "calibration_dev.yaml"))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    splits = [cfg["splits"]["primary"]] + list(cfg["splits"]["secondary"])
    data = {s: load_split(cfg, s) for s in splits}
    threshold = float(cfg["tuning"]["similarity_threshold"])
    rows = []
    for model_name in cfg["models"]:
        short = model_name.split("/")[-1]
        encode = encoder(model_name)
        tokens = sorted({t for s1, s2, _ in data.values() for sent in s1 + s2
                         for t in simple_tokenize(sent) if t not in stop_words})
        tok_index = {t: i for i, t in enumerate(tokens)}
        tok_emb = unit(encode(tokens))
        sent = {s: (encode(s1), encode(s2)) for s, (s1, s2, _) in data.items()}
        base = {}
        for s, (s1, s2, gold) in data.items():
            e1, e2 = sent[s]
            cos = np.einsum("ij,ij->i", e1, e2) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
            base[s] = (pearsonr(cos, gold)[0], spearmanr(cos, gold)[0])
        n_dims = tok_emb.shape[1]
        files = sorted(glob.glob(os.path.join(OUT, "mappings", short, f"{short}_*.csv")))
        descriptor_cache: dict[str, np.ndarray] = {}
        for path in files:
            rho, tau, delta = re.search(r"_([\d.]+)_([\d.]+)_([\d.]+)\.csv$", path).groups()
            mapping = pd.read_csv(path, keep_default_na=False)
            names, table = interp_dims(mapping, n_dims)
            new = [n for n in names if n not in descriptor_cache]
            if new:
                for n, v in zip(new, unit(encode(new))):
                    descriptor_cache[n] = v
            desc = np.stack([descriptor_cache[n] for n in names])
            token_dims = (tok_emb @ desc.T >= threshold).astype(np.float64) @ table.astype(np.float64) > 0
            for s, (s1, s2, gold) in data.items():
                mask = np.zeros((len(s1), n_dims), dtype=bool)
                for i, (a, b) in enumerate(zip(s1, s2)):
                    for t in simple_tokenize(a) + simple_tokenize(b):
                        if t not in stop_words:
                            mask[i] |= token_dims[tok_index[t]]
                e1, e2 = sent[s]
                for boost in cfg["tuning"]["boost"]:
                    for dampen in cfg["tuning"]["dampen"]:
                        cos = tuned_cos(e1, e2, mask, boost, dampen)
                        p, r = pearsonr(cos, gold)[0], spearmanr(cos, gold)[0]
                        rows.append({"model": model_name, "rho": float(rho), "tau": int(tau), "delta": float(delta),
                                     "split": s, "boost": boost, "dampen": dampen,
                                     "untuned_pearson": base[s][0], "untuned_spearman": base[s][1],
                                     "pearson": p, "spearman": r,
                                     "diff_pearson": p - base[s][0], "diff_spearman": r - base[s][1],
                                     "mean_flagged_dims": float(mask.sum(axis=1).mean()),
                                     "n_relations": len(mapping)})
            print(f"{short} {rho} {tau} {delta}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "grid_scores.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
