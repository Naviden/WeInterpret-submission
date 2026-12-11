"""Part-of-speech extension for WordNet paths (Experiment 7).

WeInterpret builds relations from WordNet hypernym paths, and only the noun and
verb hierarchies have hypernyms. Adjectives and adverbs have none - the lowest
common hypernym of `happy.a.01` and `sad.a.01` is empty - so under the original
pipeline they can never contribute a path, and the vocabulary frames of
Experiments 1-6 were noun lemmas only.

This module bridges non-noun words into the noun hierarchy through WordNet's own
lexical links, never through a hand-written table:

* adjectives (``a`` and satellite ``s``): the synset's ``attributes()`` and the
  word's ``derivationally_related_forms()`` that are nouns
  (``happy`` -> ``happiness.n.01``, ``afraid`` -> ``fear.n.01``);
* adverbs (``r``): ``pertainyms()`` to an adjective, then that adjective's bridge
  (``quickly`` -> ``quick`` -> ``quickness.n.01``);
* verbs (``v``): noun ``derivationally_related_forms()``, used only as a fallback
  because verbs already have their own hierarchy.

The extended strategy is a strict superset of ``MostFrequentSense``: it first
tries exactly the original native sense pairs in the original order, and only
when none of them yields a path does it try pairs involving a bridged noun
sense. Every pair the original strategy connects is therefore connected
identically, and a test enforces that.
"""

from __future__ import annotations

from functools import lru_cache

from nltk.corpus import wordnet as wn

from src.senses import wordnet_paths as wp

BRIDGE_VERSION = 1


def _noun_synsets_of_lemmas(lemmas) -> list:
    out = [l.synset() for l in lemmas if l.synset().pos() == "n"]
    return sorted(set(out), key=lambda s: s.name())


def _matching_lemmas(synset, word: str) -> list:
    target = word.lower()
    return [l for l in synset.lemmas() if l.name().lower() == target]


def _adjective_bridge(synset, word: str) -> list:
    bridged = sorted((s for s in synset.attributes() if s.pos() == "n"),
                     key=lambda s: s.name())
    for lemma in _matching_lemmas(synset, word):
        bridged += _noun_synsets_of_lemmas(lemma.derivationally_related_forms())
    return bridged


@lru_cache(maxsize=200_000)
def noun_bridges(word: str) -> tuple:
    """Noun synsets reachable from the word's NON-noun senses, deterministic order.

    Order: the word's synsets in WordNet order; within one synset, attributes then
    derivational forms, each sorted by synset name; duplicates keep their first
    position.
    """
    bridged: list = []
    for synset in wn.synsets(word):
        pos = synset.pos()
        if pos in ("a", "s"):
            bridged += _adjective_bridge(synset, word)
        elif pos == "r":
            for lemma in _matching_lemmas(synset, word):
                for adjective in sorted(lemma.pertainyms(), key=lambda l: l.synset().name()):
                    bridged += _adjective_bridge(adjective.synset(), adjective.name())
        elif pos == "v":
            for lemma in _matching_lemmas(synset, word):
                bridged += _noun_synsets_of_lemmas(lemma.derivationally_related_forms())
    seen, ordered = set(), []
    for synset in bridged:
        if synset not in seen:
            seen.add(synset)
            ordered.append(synset)
    return tuple(ordered)


def native_synsets(word: str) -> tuple:
    return tuple(wn.synsets(word))


def has_hierarchy(word: str) -> bool:
    """True when the word can enter any path: a noun or verb sense, or a bridge."""
    if any(s.pos() in ("n", "v") for s in native_synsets(word)):
        return True
    return bool(noun_bridges(word))


class PosExtendedMFS:
    """``MostFrequentSense`` over native senses, then over bridged noun senses."""

    name = "mfs-posx"

    def __init__(self, pos: str | None = None):
        if pos is not None:
            raise ValueError("mfs-posx spans every part of speech; pos must be None")
        self.pos = None

    def path(self, word1: str, word2: str) -> list[str] | None:
        native1, native2 = native_synsets(word1), native_synsets(word2)
        # Phase 1: exactly the original strategy.
        for s1 in native1:
            for s2 in native2:
                joined = wp.join_through_ancestor(s1, s2)
                if joined:
                    return wp.anchor(joined, word1, word2)
        # Phase 2: any pair involving at least one bridged noun sense.
        full1 = native1 + tuple(s for s in noun_bridges(word1) if s not in native1)
        full2 = native2 + tuple(s for s in noun_bridges(word2) if s not in native2)
        for i, s1 in enumerate(full1):
            for j, s2 in enumerate(full2):
                if i < len(native1) and j < len(native2):
                    continue
                joined = wp.join_through_ancestor(s1, s2)
                if joined:
                    return wp.anchor(joined, word1, word2)
        return None
