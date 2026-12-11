"""Section 4: Task 4 repeated with mappings built at tau = 50 (configs/semantic_similarity_tau50.yaml).

    PYTHONHASHSEED=0 python scripts/calibration_dev/task4_tau50.py      # -> results/semantic_similarity_tau50/
"""
import json
import os
import pickle
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "calibration_dev"))
import grid  # noqa: E402  (puts the repository root on sys.path)

OUT = os.path.join(ROOT, "results", "semantic_similarity_tau50")
REL = os.path.join("results", "semantic_similarity_tau50")


def main() -> int:
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "semantic_similarity_tau50.yaml")))
    words = pickle.load(open(os.path.join(ROOT, cfg["seed_words"]), "rb"))
    sets = {name: (s["rho"], s["tau"], s["delta"]) for name, s in cfg["mappings"].items()}
    overlap = {}
    for model in cfg["models"]:
        maps = grid.build(words, model, list(sets.values()), os.path.join(ROOT, "results", "calibration_dev", "cache", "20NG"))
        released = pd.read_csv(os.path.join(ROOT, "data", "mappings", "20NG", f"peculiar_df_{model}_20NG.csv"),
                               keep_default_na=False)
        for name, key in sets.items():
            d = os.path.join(OUT, "mappings", name)
            os.makedirs(d, exist_ok=True)
            maps[key].to_csv(os.path.join(d, f"peculiar_df_{model}_20NG.csv"), index=False)
            a, b = grid.assignments(maps[key]), grid.assignments(released)
            overlap[f"{model}/{name}"] = round(len(a & b) / len(a | b), 4)
    json.dump(overlap, open(os.path.join(OUT, "jaccard_vs_released.json"), "w"), indent=2)

    from experiments.semantic_similarity import run as task4
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "semantic_similarity.yaml")))
    for name in sets:
        c = dict(base)
        c["mapping"] = {"dir": os.path.join(REL, "mappings", name), "file": base["mapping"]["file"]}
        cpath = os.path.join(OUT, f"config_{name}.yaml")
        yaml.safe_dump(c, open(cpath, "w"), sort_keys=False)
        task4.main(["--config", cpath, "--out", os.path.join(OUT, name)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
