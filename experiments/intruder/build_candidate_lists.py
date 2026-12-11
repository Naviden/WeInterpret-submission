"""Task 1: candidate intruder lists.

For each mapping file of data/mappings/{20NG,emotion,banking,sms_spam,trec} and
five draws per file: pick a random dimension, take its three sense words that
occur least often in relations of other dimensions, add the first lemma of a
random WordNet noun or verb synset as the intruder, and shuffle. The 30
evaluation lists (data/intruder/evaluation_lists.csv) were
selected by hand from data/intruder/candidate_lists.csv, the output of this
procedure.

    python -m experiments.intruder.build_candidate_lists
"""

from __future__ import annotations

import os
import random
import sys
from glob import glob

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import src.functions as fn  # noqa: E402


def sense_words_of_random_dimension(mapping_csv: str, top_n: int = 3) -> list[str]:
    df = pd.read_csv(mapping_csv)
    dt = df[["level_0", "level_1", "flagged_columns"]].copy()
    dt["dims"] = dt["flagged_columns"].apply(lambda s: [int(x) for x in s.split(", ")])
    exploded = dt[["level_0", "level_1", "dims"]].explode("dims")
    exploded.columns = ["word1", "word2", "integer"]
    dim = random.choice(exploded["integer"].unique())
    target = set(exploded[exploded["integer"] == dim]["word1"]).union(exploded[exploded["integer"] == dim]["word2"])
    others = exploded[(exploded["word1"].isin(target) | exploded["word2"].isin(target)) & (exploded["integer"] != dim)]
    counts: dict[str, int] = {}
    for _, row in others.iterrows():
        for word in (row["word1"], row["word2"]):
            if word in target:
                counts[word] = counts.get(word, 0) + 1
    return sorted(target, key=lambda w: (counts.get(w, 0), w))[:top_n]


def main() -> int:
    files = []
    for dataset in ("20NG", "emotion", "banking", "sms_spam", "trec"):
        files += glob(os.path.join(ROOT, "data", "mappings", dataset, "*.csv"))
    rows = []
    for path in files:
        name = os.path.basename(path).replace(".csv", "")
        for _ in range(5):
            words = sense_words_of_random_dimension(path) + [intruder := fn.get_random_sense()]
            random.shuffle(words)
            if len(words) == 4:
                rows.append([name, words, intruder])
    out = os.path.join(ROOT, "data", "intruder", "candidate_lists_regenerated.csv")
    pd.DataFrame(rows, columns=["mapping", "list", "intruder"]).to_csv(out, index=False)
    print(f"{len(rows)} lists -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
