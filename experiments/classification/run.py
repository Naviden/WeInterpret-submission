"""Task 3: classification via dimension tuning (Section 5.5, Tables 5 and 10).

For each (dataset, model) cell the runner embeds the texts, marks for each text
the coordinates whose WeInterpret sense words it contains, multiplies marked
coordinates by a boost b and the others by a dampen d, and retrains logistic
regression. The (b, d) setting is selected on a validation split by macro-F1 and
the test split is scored once against the untuned classifier trained on the same
split. The null repeats the identical procedure with dimension labels randomly
permuted.

    python -m experiments.classification.run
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
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "configs", "classification.yaml")
OUT_DIR = os.path.join(ROOT, "results", "classification")
TOKEN = re.compile(r"\b\w+\b")


def sha256_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def seed_for(*parts) -> int:
    return int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:16], 16)


# -- data -------------------------------------------------------------------

def load_dataset(name: str, spec: dict) -> tuple[list[str], np.ndarray]:
    if spec["loader"] == "sklearn.fetch_20newsgroups":
        from sklearn.datasets import fetch_20newsgroups
        data = fetch_20newsgroups(subset=spec["subset"], remove=tuple(spec["remove"]))
        n = int(spec["first_n"])
        return list(data.data[:n]), np.asarray(data.target[:n])
    if spec["loader"] == "pinned_parquet":
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(spec["hf_id"], spec["file"], repo_type="dataset",
                               revision=spec["revision"])
        table = pq.read_table(path)
        n = int(spec["first_n"])
        return (table.column(spec.get("text_column", "text")).to_pylist()[:n],
                np.asarray(table.column(spec.get("label_column", "label")).to_pylist()[:n]))
    if spec["loader"] == "pinned_github_csv":
        import csv
        path = os.path.join(ROOT, spec["local_file"])
        if not os.path.exists(path):
            raise SystemExit(f"{name}: download {spec['source_url']} to {spec['local_file']}")
        if sha256_file(path) != spec["sha256"]:
            raise SystemExit(f"{name}: {path} does not match its pinned sha256")
        names = classlabel_names(spec)
        with open(path, encoding="utf-8") as fh:
            reader = csv.reader(fh, quotechar='"', delimiter=",",
                                quoting=csv.QUOTE_ALL, skipinitialspace=True)
            next(reader)
            rows = [(text, names.index(label)) for text, label in reader]
        n = int(spec["first_n"])
        return [t for t, _ in rows[:n]], np.asarray([lab for _, lab in rows[:n]])
    raise ValueError(f"unknown loader {spec['loader']!r} for {name}")


def classlabel_names(spec: dict) -> list[str]:
    """ClassLabel names read as text from the pinned loading script."""
    import ast
    from huggingface_hub import hf_hub_download
    script = hf_hub_download(spec["hf_id"], spec["label_script"], repo_type="dataset",
                             revision=spec["revision"])
    source = open(script, encoding="utf-8").read()
    start = source.index("names=[", source.index("ClassLabel(")) + len("names=")
    end = source.index("]", start) + 1
    return list(ast.literal_eval(source[start:end]))


# -- sense map ----------------------------------------------------------------

def reconstruct_sense_map(csv_path: str, n_dims: int, top_n: int) -> dict[int, list[str]]:
    """Dimension label (1..n_dims) -> its top_n sense words.

    A dimension's candidate words are the endpoints of the relations assigned to
    it; they are ordered by how often they occur in relations assigned to other
    dimensions (ascending, ties by word), and the first top_n are kept.
    """
    import pandas as pd

    df = pd.read_csv(csv_path, keep_default_na=False)   # the lemma "nan" is a word
    dt = df[["level_0", "level_1", "flagged_columns"]].copy()
    dt["dims"] = dt["flagged_columns"].apply(lambda s: [int(x) for x in str(s).split(", ")])
    exploded = dt[["level_0", "level_1", "dims"]].explode("dims")
    exploded.columns = ["word1", "word2", "integer"]
    exploded["integer"] = exploded["integer"].astype(int)

    sense_map: dict[int, list[str]] = {}
    for label in range(1, n_dims + 1):
        subset = exploded[exploded["integer"] == label]
        target = set(subset["word1"]).union(set(subset["word2"]))
        if not target:
            sense_map[label] = []
            continue
        red = exploded[(exploded["word1"].isin(target) | exploded["word2"].isin(target))
                       & (exploded["integer"] != label)]
        counts: dict[str, int] = {}
        for w1, w2 in zip(red["word1"], red["word2"]):
            for word in (w1, w2):
                if word in target:
                    counts[word] = counts.get(word, 0) + 1
        ordered = sorted(target, key=lambda w: (counts.get(w, 0), w), reverse=False)
        sense_map[label] = ordered[:top_n]
    return sense_map


def label_match_matrix(texts: list[str], sense_map: dict[int, list[str]], n_dims: int) -> np.ndarray:
    """M[i, label-1] = True when text i shares a token with that label's sense words."""
    token_sets = [set(TOKEN.findall(t.lower())) for t in texts]
    matrix = np.zeros((len(texts), n_dims), dtype=bool)
    for label, words in sense_map.items():
        if not words:
            continue
        keys = set(words)
        for i, tokens in enumerate(token_sets):
            if tokens & keys:
                matrix[i, label - 1] = True
    return matrix


def coordinate_mask(label_mask: np.ndarray, permutation: np.ndarray | None = None) -> np.ndarray:
    """Coordinate k is marked when label k+1 matched (labels are 1-based); the
    null permutes which coordinate each label marks."""
    return label_mask if permutation is None else label_mask[:, permutation]


def tune(features: np.ndarray, mask: np.ndarray, boost: float, dampen: float) -> np.ndarray:
    return features * np.where(mask, boost, dampen)


# -- model fitting ----------------------------------------------------------

def fit_predict(x_train, y_train, x_eval_list, cfg):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=int(cfg["max_iter"]),
                             random_state=int(cfg["random_state"]))
    clf.fit(x_train, y_train)
    return [clf.predict(x) for x in x_eval_list]


def scores(y_true, y_pred) -> tuple[float, float]:
    from sklearn.metrics import accuracy_score, f1_score
    return (100 * accuracy_score(y_true, y_pred),
            100 * f1_score(y_true, y_pred, average="macro"))


def grid_values(spec: dict) -> list[float]:
    start, stop, num = spec["linspace"]
    return [float(v) for v in np.round(np.linspace(start, stop, int(num)), 2)]


def run_grid(x_train, y_train, evals, mask_train, masks_eval, boosts, dampens, clf_cfg):
    """Every grid setting, fitted once and scored on every evaluation split."""
    cells = []
    for b in boosts:
        for d in dampens:
            preds = fit_predict(tune(x_train, mask_train, b, d), y_train,
                                [tune(x, m, b, d) for x, m in zip(evals[0], masks_eval)],
                                clf_cfg)
            cells.append({"boost": b, "dampen": d, "preds": preds})
    return cells


def select_on(cells, y, split_index, key):
    """Best setting by metric on one split; ties: identity first, then closeness to it."""
    def rank(c):
        acc, f1 = scores(y, c["preds"][split_index])
        value = f1 if key == "f1" else acc
        is_identity = c["boost"] == 1.0 and c["dampen"] == 1.0
        distance = abs(c["boost"] - 1.0) + abs(1.0 - c["dampen"])
        return (-value, not is_identity, distance)
    return min(cells, key=rank)


def paired_bootstrap(y, base_pred, tuned_pred, resamples, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    d_acc, d_f1 = [], []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        a0, f0 = scores(y[idx], base_pred[idx])
        a1, f1 = scores(y[idx], tuned_pred[idx])
        d_acc.append(a1 - a0)
        d_f1.append(f1 - f0)
    return {"acc_ci": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
            "f1_ci": [float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))]}


# -- one (dataset, model) cell ----------------------------------------------

def run_cell(dataset: str, model_name: str, cfg: dict) -> dict[str, Any]:
    from joblib import Parallel, delayed
    from sentence_transformers import SentenceTransformer
    from sklearn.model_selection import train_test_split

    started = time.time()
    spec = cfg["datasets"][dataset]
    texts, labels = load_dataset(dataset, spec)
    encoder = SentenceTransformer(model_name, revision=cfg["model_revisions"][model_name])
    features = np.asarray(encoder.encode(texts, show_progress_bar=False), dtype=np.float64)
    n_dims = features.shape[1]

    csv_path = mapping_csv(cfg, dataset, model_name)
    sense_map = reconstruct_sense_map(csv_path, n_dims, int(cfg["sense_map"]["top_n"]))
    labels_mask = label_match_matrix(texts, sense_map, n_dims)

    idx = np.arange(len(texts))
    tr80, te = train_test_split(idx, **cfg["splits"]["test"])
    val_cfg = cfg["splits"]["validation"]
    stratified = validation_is_stratified(labels[tr80], val_cfg)
    tr60, va = train_test_split(tr80, test_size=val_cfg["fraction_of_train"],
                                random_state=val_cfg["random_state"],
                                stratify=labels[tr80] if stratified else None)

    boosts, dampens = grid_values(cfg["grid"]["boost"]), grid_values(cfg["grid"]["dampen"])
    clf_cfg = cfg["classifier"]
    X, y = features, labels
    out: dict[str, Any] = {"dataset": dataset, "model": model_name, "n_dims": n_dims,
                           "n_texts": len(texts),
                           "split_sizes": {"train": len(tr60), "validation": len(va), "test": len(te)},
                           "validation_stratified": stratified,
                           "n_classes": int(len(set(labels.tolist()))),
                           "fraction_texts_with_any_boost": float(labels_mask.any(axis=1).mean())}

    base_val, base_te = fit_predict(X[tr60], y[tr60], [X[va], X[te]], clf_cfg)
    acc_base, f1_base = scores(y[te], base_te)

    mask = coordinate_mask(labels_mask)
    grid = run_grid(X[tr60], y[tr60], [[X[va], X[te]]], mask[tr60],
                    [mask[va], mask[te]], boosts, dampens, clf_cfg)
    chosen = select_on(grid, y[va], 0, "f1")
    acc_t, f1_t = scores(y[te], chosen["preds"][1])
    boot = paired_bootstrap(y[te], base_te, chosen["preds"][1],
                            int(cfg["statistics"]["bootstrap_resamples"]),
                            seed_for("table2_boot", dataset, model_name))
    out["tuned"] = {"selected_cell": [chosen["boost"], chosen["dampen"]],
                    "selected_is_identity": chosen["boost"] == 1.0 and chosen["dampen"] == 1.0,
                    "test_acc_delta_pp": acc_t - acc_base, "test_f1_delta_pp": f1_t - f1_base,
                    **boot}

    def one_draw(draw):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            perm = np.random.default_rng(seed_for("table2_null", dataset, model_name, draw)
                                         ).permutation(n_dims)
            m = coordinate_mask(labels_mask, permutation=perm)
            cells = run_grid(X[tr60], y[tr60], [[X[va], X[te]]], m[tr60],
                             [m[va], m[te]], boosts, dampens, clf_cfg)
            pick = select_on(cells, y[va], 0, "f1")
            a, f = scores(y[te], pick["preds"][1])
            return {"acc": a - acc_base, "f1": f - f1_base}

    n_draws = int(cfg["null"]["n_draws"])
    draws = Parallel(n_jobs=-1)(delayed(one_draw)(i) for i in range(n_draws))
    f1s = np.array([d["f1"] for d in draws])
    accs = np.array([d["acc"] for d in draws])
    out["random_dimension_null"] = {
        "n_draws": n_draws,
        "test_f1_delta": {"mean": float(f1s.mean()), "p2_5": float(np.percentile(f1s, 2.5)),
                          "p97_5": float(np.percentile(f1s, 97.5))},
        "test_acc_delta": {"mean": float(accs.mean()), "p2_5": float(np.percentile(accs, 2.5)),
                           "p97_5": float(np.percentile(accs, 97.5))},
        "p_value_f1": float((1 + (f1s >= out["tuned"]["test_f1_delta_pp"]).sum()) / (1 + n_draws)),
        "p_value_acc": float((1 + (accs >= out["tuned"]["test_acc_delta_pp"]).sum()) / (1 + n_draws)),
    }
    out["provenance"] = {"mapping_csv": os.path.relpath(csv_path, ROOT),
                         "mapping_csv_sha256": sha256_file(csv_path),
                         "seconds": round(time.time() - started, 1)}
    return out


def load_config(path: str) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def cells(cfg: dict) -> list[tuple[str, str]]:
    out = []
    for model_name, spec in cfg["models"].items():
        for dataset in cfg["datasets"]:
            if dataset in (spec or {}).get("datasets", cfg["datasets"]):
                out.append((dataset, model_name))
    return out


def mapping_csv(cfg: dict, dataset: str, model_name: str) -> str:
    spec = cfg["datasets"][dataset]
    pattern = (cfg["models"][model_name] or {}).get("mapping_file", "peculiar_df_{model}_{suffix}.csv")
    return os.path.join(ROOT, spec["mapping_dir"],
                        pattern.format(model=model_name.split("/")[-1], suffix=spec["mapping_suffix"]))


def validation_is_stratified(train_labels: np.ndarray, val_cfg: dict) -> bool:
    if not val_cfg.get("stratify"):
        return False
    if val_cfg.get("fallback_if_any_class_below_2") == "unstratified":
        return int(np.unique(train_labels, return_counts=True)[1].min()) >= 2
    return True


def cell_filename(dataset: str, model_name: str) -> str:
    return f"{dataset}__{model_name.replace('/', '--')}.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    for dataset, model_name in cells(cfg):
        target = os.path.join(args.out, cell_filename(dataset, model_name))
        if os.path.exists(target):
            print(f"[done earlier] {dataset} x {model_name}")
            continue
        result = run_cell(dataset, model_name, cfg)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True, default=float)
        print(f"[done] {dataset:14s} {model_name:36s} dF1={result['tuned']['test_f1_delta_pp']:+.3f}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
