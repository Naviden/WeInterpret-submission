"""Reading per-relation measurements written by experiments.relation_comparison."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

PRIMARY_METHOD = "weinterpret_rsca"
PRIMARY_K = 2
AUC_KEY = "held_out_relation_auc"


def load_relations(root: str) -> list[dict]:
    path = f"{root}/per_relation_measurements.jsonl"
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def require_complete(root: str, rows: list[dict]) -> None:
    """Refuse to summarise a run that did not finish."""
    problems = []
    if not os.path.exists(f"{root}/RUN_COMPLETE.json"):
        problems.append("no RUN_COMPLETE.json marker")
    if not rows:
        problems.append("per_relation_measurements.jsonl is empty or absent")
    if problems:
        print("incomplete run:", "; ".join(problems), file=sys.stderr)
        raise SystemExit(2)


def auc_by_seed(rows, model, method, k=PRIMARY_K) -> dict[int, list[float]]:
    """Per-seed lists of relation-level AUCs."""
    out = defaultdict(list)
    for row in rows:
        if (row.get("model") == model and row.get("method") == method
                and int(row.get("dims_per_relation", k)) == k
                and row.get(AUC_KEY) is not None and not np.isnan(float(row[AUC_KEY]))):
            out[int(row["seed"])].append(float(row[AUC_KEY]))
    return dict(out)


def paired_by_seed(rows, model, baseline, k=PRIMARY_K) -> dict[int, list[float]]:
    """WeInterpret minus a baseline, paired within (seed, relation)."""
    indexed: dict[tuple, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if (row.get("model") == model and int(row.get("dims_per_relation", k)) == k
                and row.get(AUC_KEY) is not None and not np.isnan(float(row[AUC_KEY]))):
            indexed[(int(row["seed"]), row["relation"])][row["method"]] = float(row[AUC_KEY])
    out = defaultdict(list)
    for (seed, _relation), scores in indexed.items():
        if PRIMARY_METHOD in scores and baseline in scores:
            out[seed].append(scores[PRIMARY_METHOD] - scores[baseline])
    return dict(out)
