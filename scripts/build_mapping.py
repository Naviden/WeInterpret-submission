"""Build a WeInterpret dimension-relation mapping for one seed-word list and model.

This is the implementation that produced the mapping files in data/mappings
(used by the intruder study, the SHAP case study, Tasks 3 and 4) and the
calibration and ablation mappings. Steps, as in Section 3:

  1. all unordered pairs of the seed words (every list used has at least 500 words);
  2. per pair, the absolute coordinate difference and the top-rho% coordinates;
  3. the WordNet path between the two words (src.WN_functions.path_between_words_fallback):
     the first sense pair, in WordNet's order, with a lowest common hypernym,
     joined through the shortest hypernym paths to it; nodes are named by their
     synset's first lemma, endpoints by the input words;
  4. counts of (relation, coordinate) co-occurrences; relations whose largest
     count does not exceed tau are dropped;
  5. each relation's counts divided by its maximum, RCA and RSCA, and for each
     coordinate the relations within delta of its maximum RSCA.

    python scripts/build_mapping.py --dataset 20NG              # final mappings
    python scripts/build_mapping.py --dataset emotion --rho 10 --tau 50 --delta 0.05 --out <dir>
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.WN_functions as fnwn  # noqa: E402
import src.functions as fn  # noqa: E402

TRANSFORMER_MODELS = ["all-mpnet-base-v2", "all-distilroberta-v1", "all-MiniLM-L12-v2", "all-MiniLM-L6-v2",
                      "multi-qa-mpnet-base-dot-v1", "paraphrase-MiniLM-L6-v2"]
STATIC_MODELS = ["word2vec", "fasttext", "glove"]
MODELS = {
    "20NG": TRANSFORMER_MODELS + STATIC_MODELS,
    "banking": TRANSFORMER_MODELS + STATIC_MODELS,
    "sms_spam": TRANSFORMER_MODELS + STATIC_MODELS,
    "trec": TRANSFORMER_MODELS + STATIC_MODELS,
    "emotion": ["bhadresh-savani/roberta-base-emotion"] + TRANSFORMER_MODELS + STATIC_MODELS,
}
SEED_FILE = {"20NG": "list_all_words_for_20N.pkl", "banking": "list_all_words_for_banking.pkl",
             "emotion": "list_all_words_for_emotion.pkl", "sms_spam": "list_all_words_for_sms_spam.pkl",
             "trec": "list_all_words_for_trec.pkl"}


def build_mapping(seed_words: list[str], model_name: str, rho: float, tau: int | None, delta: float) -> pd.DataFrame | None:
    """tau=None skips the count threshold (used by the ablation)."""
    df_pairs = fn.word_pair_frame(seed_words)
    pair_paths = []
    for w1, w2 in zip(df_pairs["word1"], df_pairs["word2"]):
        try:
            pair_paths.append([w1, w2, fnwn.path_between_words_fallback(w1, w2)])
        except Exception:
            pass
    pair_path_df = pd.DataFrame(pair_paths, columns=["w1", "w2", "path"])
    if model_name in STATIC_MODELS:
        pair_path_df = fn.filter_oov_rows(pair_path_df, model_name)
    if len(pair_path_df) == 0:
        return None
    pair_path_df["v1"] = [fn.compute_or_load_word_embeddings(w, model_name=model_name) for w in tqdm(pair_path_df["w1"])]
    pair_path_df["v2"] = [fn.compute_or_load_word_embeddings(w, model_name=model_name) for w in tqdm(pair_path_df["w2"])]
    pair_path_df["distance"] = [fn.elementwise_abs_diff(a, b) for a, b in zip(pair_path_df["v1"], pair_path_df["v2"])]
    pair_path_df["top"] = [fn.get_top_n_perc(d, rho) for d in tqdm(pair_path_df["distance"])]
    pair_path_df["pairs"] = [fn.overlapping_pairs(p) for p in tqdm(pair_path_df["path"])]

    # (relation, coordinate) counts; a relation is an unordered pair of path nodes
    pair_counts = defaultdict(lambda: defaultdict(int))
    for _, row in pair_path_df.iterrows():
        for index in row["top"]:
            for pair in row["pairs"]:
                pair_counts[tuple(sorted(pair))][index] += 1
    counts = pd.DataFrame(pair_counts).fillna(0).astype(int).T
    counts = counts.reindex(sorted(counts.columns), axis=1).reset_index()
    if tau is not None:
        counts = fn.filter_rows(counts, tau)               # keep relations whose largest count exceeds tau

    sf = counts.drop(columns=["level_0", "level_1"])
    sf = sf.div(sf.max(axis=1), axis=0)                    # each relation divided by its maximum count
    sf = sf[~(sf.sum(axis=1) == 0)]
    rca = sf.div(sf.sum(axis=1), axis=0) / (sf.sum(axis=0) / sf.sum().sum())
    rsca = (rca - 1) / (rca + 1)
    rsca.insert(0, "level_1", counts["level_1"])
    rsca.insert(0, "level_0", counts["level_0"])

    _rows, variances = fn.filter_high_variance_rows(rsca, threshold=0.5)
    rsca = fn.create_max_variance_dataset(rsca, variances, top_n=10000)   # the 10,000 relations of largest RSCA variance
    return fn.find_top_levels_by_column(rsca, threshold=delta)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(MODELS))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--rho", type=float, default=5)
    parser.add_argument("--tau", type=int, default=100)
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument("--seed-words", default=None, help="pickled word list (default: data/seed_words/<dataset>)")
    parser.add_argument("--out", default=None, help="output directory (default: data/mappings/<dataset>)")
    args = parser.parse_args(argv)
    seed_path = args.seed_words or os.path.join(ROOT, "data", "seed_words", SEED_FILE[args.dataset])
    seed_words = pickle.load(open(seed_path, "rb"))
    out_dir = args.out or os.path.join(ROOT, "data", "mappings", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    for model_name in args.models or MODELS[args.dataset]:
        mapping = build_mapping(seed_words, model_name, args.rho, args.tau, args.delta)
        if mapping is None:
            print(f"{model_name}: no word pairs left, skipped")
            continue
        short = model_name.split("/")[-1]
        name = f"{short}_{args.dataset}.csv" if "/" in model_name else f"peculiar_df_{short}_{args.dataset}.csv"
        mapping.to_csv(os.path.join(out_dir, name), index=False)
        print(f"{model_name}: {len(mapping)} relations -> {os.path.join(out_dir, name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
