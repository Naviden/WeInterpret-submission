"""Appendix A: mappings for the cumulative ablation.

Step 0 is the full configuration (rho = 5, tau = 100, delta = 0.01). Step 1 sets
rho = 0, so only each pair's largest-difference coordinate(s) are counted;
step 2 also removes the count threshold; step 3 also sets delta to infinity, so
every relation is retained for every coordinate (RSCA no longer filters).
Seed words: 20NG, Emotion and SMS Spam. Writes results/ablation/mappings/ab_<dataset>_<model>_<step>.csv.

    python scripts/ablation/build_ablation_mappings.py
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_mapping import STATIC_MODELS, TRANSFORMER_MODELS, build_mapping  # noqa: E402

MODELS = ["bhadresh-savani/roberta-base-emotion"] + TRANSFORMER_MODELS + STATIC_MODELS
STEPS = {"00": (5, 100, 0.01), "01": (0, 100, 0.01), "02": (0, None, 0.01), "03": (0, None, np.inf)}
SEEDS = {"20NG": "20N", "emotion": "emotion", "sms_spam": "sms_spam"}


def main() -> int:
    out_dir = os.path.join(ROOT, "results", "ablation", "mappings")
    os.makedirs(out_dir, exist_ok=True)
    for dataset, seed_file in SEEDS.items():
        words = pickle.load(open(os.path.join(ROOT, "data", "seed_words", f"list_all_words_for_{seed_file}.pkl"), "rb"))
        for model_name in MODELS:
            for step, (rho, tau, delta) in STEPS.items():
                mapping = build_mapping(words, model_name, rho, tau, delta)
                if mapping is not None:
                    name = f"ab_{dataset}_{model_name.replace('/', '_')}_{step}.csv"
                    mapping.to_csv(os.path.join(out_dir, name), index=False)
                    print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
