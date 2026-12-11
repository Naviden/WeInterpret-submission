"""Own-label dimension selection for transformed spaces, and method-independent relations.

The relation comparison (Section 5.2) compares, inside a SPINE or POLAR space, the
dimensions WeInterpret selects for a WordNet relation with the dimensions the space's own interpretation
selects. The benchmark asks which dimensions carry a relation, so a space's own
labels need a bridge to relations. The bridge used here is the same for every
labelling and reads only discovery words:

* A relation is an unordered pair {p, q} of adjacent names on a WordNet word path
  (first lemma names, as in `src.senses.wordnet_paths`).
* A word *carries* the relation when {p, q} is an adjacent step on the word's own
  hypernym chain: its first noun synset up to the root, named the same way, with
  the bottom element replaced by the word. A pair of words carries the relation
  when exactly one of them sits below that step, which is when the pair's path
  crosses it.
* A labelling assigns words to a dimension. Its score for (relation, dimension)
  is how over-represented relation-carrying words are among the dimension's label
  words, relative to their rate among all discovery words (lift).

Two labellings are implemented:

* `top_words_scores`: each dimension labelled by its top-N discovery words (the
  interpretation SPINE gives its units; with `poles="both"` also the bottom-N,
  for signed coordinates, the score being the larger of the two lifts).
* `antonym_axis_scores`: each POLAR axis labelled by its own antonym pair (the
  interpretation POLAR gives its axes); score = number of the two pole words that
  carry the relation.

Ties are broken by a vanishing deterministic random term, so a relation the
labels say nothing about gets a random selection rather than always the
lowest-indexed dimensions.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

TIE_BREAK = 1e-9


def _name(synset) -> str:
    return synset.lemma_names()[0]


@lru_cache(maxsize=200_000)
def word_steps(word: str) -> frozenset:
    """Unordered adjacent steps on the word's hypernym chain (first noun sense)."""
    from src.senses import wordnet_paths as wp
    candidates = wp.synsets(word, "n")
    if not candidates:
        return frozenset()
    synset = candidates[0]
    roots = sorted(synset.root_hypernyms(), key=lambda s: s.name())
    if not roots:
        return frozenset()
    chain = wp.path_to_ancestor(synset, roots[0])
    if not chain:
        return frozenset()
    names = [word] + [_name(s) for s in chain[1:]]
    return frozenset(tuple(sorted((names[i], names[i + 1]))) for i in range(len(names) - 1))


def carries(words: Sequence[str], relations: Sequence[tuple[str, str]]) -> np.ndarray:
    """Boolean matrix (words x relations): does the word's chain contain the step."""
    keys = [tuple(sorted(r)) for r in relations]
    out = np.zeros((len(words), len(keys)), dtype=bool)
    for i, w in enumerate(words):
        steps = word_steps(w)
        for j, k in enumerate(keys):
            out[i, j] = k in steps
    return out


def tie_break(relation: tuple[str, str], seed: int, n_dims: int) -> np.ndarray:
    digest = hashlib.sha256("\x1f".join(["own_label_tie", str(seed), *relation]).encode()).hexdigest()
    return TIE_BREAK * np.random.default_rng(int(digest[:16], 16)).random(n_dims)


def top_words_scores(model, words: Sequence[str], relations, n_dims: int, *, top_n: int = 10,
                     poles: str = "top", seed: int = 0) -> tuple[dict, dict]:
    """Lift of relation-carrying words among each dimension's top-N (and bottom-N) discovery words."""
    words = list(words)
    matrix = model.encode(words)
    keep = ~np.isnan(matrix).any(axis=1)
    words = [w for w, k in zip(words, keep) if k]
    matrix = matrix[keep][:, :n_dims]
    hits = carries(words, relations).astype(float)               # (W, R)
    base = hits.mean(axis=0)                                      # (R,)
    n = min(top_n, len(words))
    top = np.argsort(-matrix, axis=0, kind="stable")[:n]          # (n, D)
    lift = hits[top].mean(axis=0)                                 # (D, R)
    if poles == "both":
        bottom = np.argsort(matrix, axis=0, kind="stable")[:n]
        lift = np.maximum(lift, hits[bottom].mean(axis=0))
    elif poles != "top":
        raise ValueError(f"poles must be 'top' or 'both', got {poles!r}")
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(base > 0, lift / np.where(base > 0, base, 1.0), 0.0)
    out, info = {}, {"n_words": len(words), "top_n": n, "poles": poles, "zero_base": 0, "no_label_hit": 0}
    for j, relation in enumerate(relations):
        info["zero_base"] += int(base[j] == 0)
        info["no_label_hit"] += int(not (lift[:, j] > 0).any())
        out[relation] = lift[:, j] + tie_break(relation, seed, n_dims)
    return out, info


def antonym_axis_scores(axis_pairs: Sequence[tuple[str, str]], relations, n_dims: int, *, seed: int = 0) -> tuple[dict, dict]:
    """Per POLAR axis: how many of its two antonym words carry the relation."""
    keys = [tuple(sorted(r)) for r in relations]
    scores = np.zeros((n_dims, len(keys)))
    for d, (a, b) in enumerate(list(axis_pairs)[:n_dims]):
        for word in (a, b):
            steps = word_steps(word)
            for j, k in enumerate(keys):
                scores[d, j] += k in steps
    out, info = {}, {"n_axes": int(min(len(axis_pairs), n_dims)), "no_label_hit": 0}
    for j, relation in enumerate(relations):
        info["no_label_hit"] += int(not (scores[:, j] > 0).any())
        out[relation] = scores[:, j] + tie_break(relation, seed, n_dims)
    return out, info


# -- method-independent relation candidates ------------------------------------------

def discovery_step_counts(pairs: Iterable[tuple[str, str]], senses) -> Counter:
    """Number of discovery pairs whose path contains each unordered step."""
    counts: Counter = Counter()
    for a, b in pairs:
        path = senses.path(a, b)
        if not path:
            continue
        counts.update({tuple(sorted((path[i], path[i + 1]))) for i in range(len(path) - 1)})
    return counts


def independent_candidates(counts: Counter, *, seed: int, min_pairs: int) -> list[tuple[tuple[str, str], int]]:
    """Relations with enough discovery support, in a seeded order that no method influences."""
    eligible = [(r, c) for r, c in counts.items() if c >= min_pairs]
    key = lambda item: hashlib.sha256("\x1f".join(["relation_order", str(seed), *item[0]]).encode()).hexdigest()
    return sorted(eligible, key=key)


def orientation_free_rsca(normalized, relations, n_dims) -> dict:
    """WeInterpret's RSCA score for an unordered relation: per dimension, the larger of its two orientations."""
    numeric = normalized.drop(columns=["level_0", "level_1"], errors="ignore")
    rows: dict = {}
    for position, (a, b) in enumerate(zip(normalized["level_0"], normalized["level_1"])):
        vec = np.zeros(n_dims)
        for column in numeric.columns:
            dim = int(column) - 1
            if 0 <= dim < n_dims:
                v = float(numeric.iloc[position][column])
                vec[dim] = v if np.isfinite(v) else 0.0
        key = tuple(sorted((a, b)))
        rows[key] = np.maximum(rows[key], vec) if key in rows else vec
    return {r: rows[tuple(sorted(r))] for r in relations if tuple(sorted(r)) in rows}


def orientation_free_frequency(frequency_matrix, relations, n_dims) -> dict:
    """Raw co-occurrence count for an unordered relation: the two orientations summed."""
    rows: dict = {}
    for key, row in frequency_matrix.iterrows():
        vec = np.zeros(n_dims)
        for column in frequency_matrix.columns:
            dim = int(column) - 1
            if 0 <= dim < n_dims:
                vec[dim] = float(row[column])
        k = tuple(sorted(key))
        rows[k] = rows[k] + vec if k in rows else vec
    return {r: rows[tuple(sorted(r))] for r in relations if tuple(sorted(r)) in rows}
