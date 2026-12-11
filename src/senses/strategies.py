"""Sense selection for the relation comparison (Section 5.2).

`MostFrequentSense` considers sense pairs in WordNet's order (across parts of
speech when `pos` is None) and uses the first pair with a lowest common
hypernym. For a vocabulary of noun lemmas whose first WordNet sense is a noun,
this selects each word's most frequent noun synset.

A strategy exposes `.name` and `.path(word1, word2) -> list[str] | None`.
"""

from __future__ import annotations

from src.senses import wordnet_paths as wp


class MostFrequentSense:
    def __init__(self, pos: str | None = None):
        self.pos = pos
        self.name = "mfs" if pos is None else f"mfs-{pos}"

    def path(self, word1: str, word2: str) -> list[str] | None:
        for s1 in wp.synsets(word1, self.pos):
            for s2 in wp.synsets(word2, self.pos):
                joined = wp.join_through_ancestor(s1, s2)
                if joined:
                    return wp.anchor(joined, word1, word2)
        return None


STRATEGIES = {"mfs": MostFrequentSense}


def load(name: str, **kwargs):
    if name == "mfs-posx":                    # Appendix: extension beyond nouns
        from src.senses.pos_extension import PosExtendedMFS
        return PosExtendedMFS(**kwargs)
    if name not in STRATEGIES:
        raise ValueError(f"unknown sense strategy {name!r}; expected one of {sorted(STRATEGIES)}")
    return STRATEGIES[name](**kwargs)
