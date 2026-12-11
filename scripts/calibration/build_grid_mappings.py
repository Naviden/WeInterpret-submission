"""Calibration (Section 4): build one mapping per (rho, tau, delta) grid point.

Uses the Emotion seed words (data/seed_words/list_all_words_for_emotion.pkl) and
writes results/calibration/mappings/<model>/<model>_V63_<rho>_<tau>_<delta>.csv.

    python scripts/calibration/build_grid_mappings.py
"""

from __future__ import annotations

import itertools
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_mapping import build_mapping  # noqa: E402

MODELS = ["bhadresh-savani/roberta-base-emotion", "all-mpnet-base-v2", "all-distilroberta-v1", "all-MiniLM-L12-v2"]
RHO = [5, 10, 15, 20]
TAU = [50, 100, 150]
DELTA = [0.01, 0.05, 0.1, 0.15]


def main() -> int:
    seed_words = pickle.load(open(os.path.join(ROOT, "data", "seed_words", "list_all_words_for_emotion.pkl"), "rb"))
    for model_name in MODELS:
        short = model_name.split("/")[-1]
        out_dir = os.path.join(ROOT, "results", "calibration", "mappings", short)
        os.makedirs(out_dir, exist_ok=True)
        for rho, tau, delta in itertools.product(RHO, TAU, DELTA):
            path = os.path.join(out_dir, f"{short}_V63_{rho}_{tau}_{delta}.csv")
            if os.path.exists(path):
                continue
            mapping = build_mapping(seed_words, model_name, rho, tau, delta)
            if mapping is not None:
                mapping.to_csv(path, index=False)
                print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
