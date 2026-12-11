"""Task 1: accuracy of human participants and LLMs on the 30 intruder lists.

Human answers are compared with the answer key by question position; each
participant's accuracy is the share of the 30 lists answered correctly, and the
median over participants is reported per batch and over all 80 participants.
LLM accuracy uses the rule applied when the judgements were collected (the
intruder string occurs in the response) and, for comparison, exact matching of
the normalised response.

    python -m experiments.intruder.analyze
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "intruder")


def normalise(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text.lower().replace("_", " "))


def first_mentioned(response: str, words: list[str]) -> str | None:
    """The list word whose first occurrence in the response comes earliest."""
    text = " " + " ".join(normalise(response).split()) + " "
    positions = {w: text.find(" " + " ".join(normalise(w).split()) + " ") for w in words}
    found = {w: p for w, p in positions.items() if p >= 0}
    return min(found, key=found.get) if found else None


def main() -> int:
    key = pd.read_csv(os.path.join(DATA, "evaluation_lists.csv"))["intruder"].tolist()
    per_participant, per_question = {}, np.zeros(len(key))
    total = 0
    for batch in ("batch1", "batch2"):
        answers = pd.read_csv(os.path.join(DATA, f"human_responses_{batch}.csv"), keep_default_na=False)
        scores = [(answers.iloc[r].tolist() == np.array(key)).mean() for r in range(len(answers))]
        per_participant[batch] = scores
        per_question += (answers.values == np.array(key)).sum(axis=0)
        total += len(answers)
        print(f"humans, {batch}: {len(answers)} participants, median accuracy {np.median(scores):.4f}")
    pooled = per_participant["batch1"] + per_participant["batch2"]
    print(f"humans, all: {len(pooled)} participants, median {np.median(pooled):.4f}, mean {np.mean(pooled):.4f}")
    low = [(i + 1, f"{per_question[i] / total:.0%}") for i in np.argsort(per_question)[:3]]
    print(f"lowest per-question accuracy (question, share correct): {low}")

    runs = json.load(open(os.path.join(ROOT, "results", "intruder", "llm_judgements.json")))["detailed_results"]
    print("\nLLMs: recorded rule (intruder string in response) | first list word mentioned")
    for model in sorted({r["model"] for r in runs}):
        rs = [r for r in runs if r["model"] == model and r["success"]]
        lenient = sum(r["is_correct"] for r in rs)
        exact = sum((first_mentioned(r["response"], r["word_list"]) or "").lower() == r["actual_intruder"].lower()
                    for r in rs)
        print(f"  {model:36s} {lenient}/{len(rs)} = {lenient / len(rs):.1%} | {exact}/{len(rs)} = {exact / len(rs):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
