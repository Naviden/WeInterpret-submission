"""Vocabulary sampling for the relation comparison (Section 5.2)."""

from __future__ import annotations

import itertools
import random
from typing import Sequence


def wordnet_noun_lemmas(limit: int, *, pos: str = "n") -> list[str]:
    """The first `limit` distinct lemma names in WordNet's synset order, sorted."""
    from nltk.corpus import wordnet

    seen: set[str] = set()
    for synset in wordnet.all_synsets(pos):
        for lemma in synset.lemmas():
            seen.add(lemma.name())
            if len(seen) >= limit:
                return sorted(seen)
    return sorted(seen)


def pos_extended_lemmas(composition: dict[str, int]) -> list[str]:
    """A frame spanning parts of speech, built by the noun frame's own rule.

    For each part of speech in the order given (``n``, ``v``, ``a`` - which in
    NLTK includes satellites - then ``r``), take the first ``quota`` unique lemma
    names in ``wordnet.all_synsets(pos)`` order that no earlier part of speech
    already took and that can enter a WordNet path at all (a noun or verb sense,
    or a noun bridge; see ``src/senses/pos_extension.py``). The noun portion is
    therefore a prefix of ``wordnet_noun_lemmas``' enumeration.

    Returned sorted and de-duplicated. Raises when a quota cannot be filled.
    """
    from nltk.corpus import wordnet

    from src.senses.pos_extension import has_hierarchy

    chosen: list[str] = []
    taken: set[str] = set()
    for pos, quota in composition.items():
        got = 0
        seen: set[str] = set()
        for synset in wordnet.all_synsets(pos):
            for lemma in synset.lemmas():
                name = lemma.name()
                if name in seen or name in taken:
                    continue
                seen.add(name)
                if pos in ("a", "r") and not has_hierarchy(name):
                    continue
                chosen.append(name)
                taken.add(name)
                got += 1
                if got >= quota:
                    break
            if got >= quota:
                break
        if got < quota:
            raise ValueError(f"part of speech {pos!r}: only {got} of {quota} eligible lemmas")
    return sorted(set(chosen))


def sample_words(*, n_words: int = 1000, pool_size: int = 5000, mode: str = "random", seed: int = 42,
                 candidates: Sequence[str] | None = None) -> list[str]:
    """A seeded uniform sample of `n_words` lemmas from the first `pool_size` noun
    lemmas, or from `candidates` when given (the part-of-speech-extended frame)."""
    if mode != "random":
        raise ValueError(f"unknown mode {mode!r}; only 'random' is supported")
    pool = list(candidates) if candidates is not None else wordnet_noun_lemmas(pool_size)
    return random.Random(seed).sample(pool, min(n_words, len(pool)))


def word_pairs(words: Sequence[str]) -> list[tuple[str, str]]:
    """All unordered pairs, in a deterministic order."""
    return list(itertools.combinations(sorted(set(words)), 2))
