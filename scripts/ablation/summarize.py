"""Appendix A, Table 7: senses, senses per dimension and dimension coverage.

For each ablation mapping: the number of distinct senses (relation endpoints),
the mean number of senses per annotated dimension, and the number of annotated
dimensions; Table 7 averages these over the three seed-word datasets, and
coverage is the share of the model's coordinates that receive an annotation.

    python scripts/ablation/summarize.py [--mappings results/ablation/mappings]
"""

from __future__ import annotations

import argparse
import os
import re
from glob import glob

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIMS = {"all-MiniLM-L12-v2": 384, "all-MiniLM-L6-v2": 384, "all-distilroberta-v1": 768, "all-mpnet-base-v2": 768,
        "fasttext": 300, "glove": 100, "multi-qa-mpnet-base-dot-v1": 768, "paraphrase-MiniLM-L6-v2": 384,
        "roberta-base-emotion": 768, "word2vec": 300}
NAME = re.compile(r"^ab_(20NG|emotion|sms_spam)_(?:bhadresh-savani_)?(.+)_(0[0-3])\.csv$")


def metrics(path: str) -> tuple[int, float, int]:
    df = pd.read_csv(path)
    word_dims: dict = {}
    dim_words: dict = {}
    for _, row in df.iterrows():
        w1, w2 = row.iloc[0], row.iloc[1]
        dims = [int(d.strip()) for d in row.iloc[2].split(",")]
        for w in (w1, w2):
            word_dims.setdefault(w, set()).update(dims)
        for d in dims:
            dim_words.setdefault(d, set()).update([w1, w2])
    return len(word_dims), sum(len(v) for v in dim_words.values()) / len(dim_words), len(dim_words)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mappings", default=os.path.join(ROOT, "results", "ablation", "mappings"))
    args = parser.parse_args(argv)
    metrics_path = os.path.join(ROOT, "results", "ablation", "ablation_metrics.csv")
    files = sorted(glob(os.path.join(args.mappings, "ab_*.csv")))
    if files:
        rows = []
        for path in files:
            match = NAME.match(os.path.basename(path))
            if match:
                rows.append([match.group(1), match.group(2), match.group(3), *metrics(path)])
        pd.DataFrame(rows, columns=["dataset", "model", "step", "num_senses", "senses_per_dim", "total_dims"]
                     ).to_csv(metrics_path, index=False)
    table = pd.read_csv(metrics_path, dtype={"step": str})
    table["coverage_pct"] = 100 * table["total_dims"] / table["model"].map(DIMS)
    summary = table.groupby(["model", "step"])[["num_senses", "senses_per_dim", "coverage_pct"]].mean().round(1)
    for metric in ("num_senses", "senses_per_dim", "coverage_pct"):
        print(f"\n{metric} (mean over 20NG, Emotion, SMS Spam)")
        print(summary[metric].unstack("model").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
