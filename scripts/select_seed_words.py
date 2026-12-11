"""Seed words for each dataset (the vocabulary W of Section 3, Step 1).

For every class of the dataset, the n_top most frequent tokens (scikit-learn
CountVectorizer, English stop words removed) are collected; an additional stop
list is removed and words absent from WordNet are dropped. All remaining words
are used. For Banking77 the test split is processed as well and 500 WordNet noun
lemmas, sampled with seed 42 from the first 10,000, are added.

    python scripts/select_seed_words.py --dataset emotion

The 20 Newsgroups list is in data/seed_words; the lists for the other
datasets are produced with this procedure.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys

import pandas as pd
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import CountVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import src.functions as fn  # noqa: E402

STOP_20NG = {'don', 'just', 'like', 'right', 'did', 'think', 'batf', 'koresh', 'know',
             'atf', 'way', 'say', 'said', 'bd', 've', 'does', 'use', 'good', 'didn',
             'll', 'make', 'used', 'second', 'davidians', 'maybe', 'point', 've', 'need',
             'really', 'want', 'actually', 'sure', 'probably', 'isn', 'doesn', 'started',
             'let', 'thing', 'look', 'read', 'post', 'rights', 'com', 'thought', 'got',
             'things', 'day', 'away', 'seen', 'tell', 'likely', 'problem', 'question', 'lot',
             'going', 'come', 'wouldn', 'especially', 'saw', 'necessary', 'anybody', 'wasn', 'using'}
# The list used for the other datasets; the adjacent literals 'using' 'let'
# concatenate to the single entry 'usinglet', as in the lists that were used.
STOP_OTHER = {'don', 'just', 'like', 'right', 'did', 'think', 'know',
              'way', 'say', 'said', 've', 'does', 'use', 'good', 'didn',
              'll', 'make', 'used', 'second', 'maybe', 'point', 'need',
              'really', 'want', 'actually', 'sure', 'probably', 'isn', 'doesn',
              'started', 'let', 'thing', 'look', 'read', 'post', 'got',
              'things', 'day', 'away', 'seen', 'tell', 'likely', 'problem', 'question', 'lot',
              'going', 'come', 'wouldn', 'especially', 'saw', 'necessary', 'anybody', 'wasn', 'using'
              'let', 'came', 'self', }

NEWSGROUPS = ['alt.atheism', 'comp.graphics', 'comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware',
              'comp.sys.mac.hardware', 'comp.windows.x', 'misc.forsale', 'rec.autos', 'rec.motorcycles',
              'rec.sport.baseball', 'rec.sport.hockey', 'sci.crypt', 'sci.electronics', 'sci.med', 'sci.space',
              'soc.religion.christian', 'talk.politics.guns', 'talk.politics.mideast', 'talk.politics.misc',
              'talk.religion.misc']


def top_words(texts: list[str], n_top: int) -> list[tuple[str, int]]:
    vectorizer = CountVectorizer(stop_words=list(text.ENGLISH_STOP_WORDS))
    X = vectorizer.fit_transform(texts)
    freq = pd.DataFrame({"word": vectorizer.get_feature_names_out(), "count": X.sum(axis=0).A1})
    top = freq.sort_values(by="count", ascending=False).head(n_top)
    return list(zip(top["word"], top["count"]))


def class_texts(dataset: str, split: str):
    """Yield the texts of each class of a dataset split."""
    if dataset == "20NG":
        from sklearn.datasets import fetch_20newsgroups
        for category in NEWSGROUPS:
            yield fetch_20newsgroups(subset=split, categories=[category], remove=("headers", "footers", "quotes")).data
        return
    from datasets import load_dataset
    hub = {"emotion": ("dair-ai/emotion", "text", "label"), "sms_spam": ("sms_spam", "sms", "label"),
           "trec": ("trec", "text", "coarse_label"), "banking": ("banking77", "text", "label")}[dataset]
    ds = load_dataset(hub[0], trust_remote_code=True) if dataset == "banking" else load_dataset(hub[0])
    df = pd.DataFrame(ds[split])
    labels = [0, 1] if dataset == "sms_spam" else list(range(len(ds[split].features[hub[2]].names)))
    for label in labels:
        yield df[df[hub[2]] == label][hub[1]].tolist()


def wordnet_filtered(pairs, stop) -> list[str]:
    words = [w.lower() for w, _count in set(pairs) if w not in stop and fn.check_presence_in_wordnet(w)]
    return list(set(words))


def select(dataset: str) -> list[str]:
    if dataset == "20NG":
        pairs = [p for texts in class_texts("20NG", "test") for p in top_words(texts, 250)]
        return wordnet_filtered(pairs, STOP_20NG)
    n_top, split = {"emotion": (1000, "test"), "sms_spam": (2000, "train"), "trec": (600, "train"),
                    "banking": (500, "train")}[dataset]
    words = wordnet_filtered([p for texts in class_texts(dataset, split) for p in top_words(texts, n_top)], STOP_OTHER)
    if dataset == "banking":
        words = list(set(words + wordnet_filtered([p for texts in class_texts(dataset, "test")
                                                   for p in top_words(texts, n_top)], STOP_OTHER)))
        from nltk.corpus import wordnet
        lemmas: list[str] = []
        for synset in wordnet.all_synsets("n"):
            for lemma in synset.lemmas():
                lemmas.append(lemma.name())
                if len(set(lemmas)) >= 10000:
                    break
            if len(set(lemmas)) >= 10000:
                break
        words = list(set(words + random.Random(42).sample(sorted(set(lemmas)), 500)))
    return words


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["20NG", "emotion", "sms_spam", "trec", "banking"])
    args = parser.parse_args(argv)
    words = select(args.dataset)
    name = "20N" if args.dataset == "20NG" else args.dataset
    path = os.path.join(ROOT, "data", "seed_words", f"list_all_words_for_{name}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(words, fh)
    print(f"{len(words)} words -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
