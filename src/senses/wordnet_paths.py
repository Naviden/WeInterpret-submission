"""WordNet path construction between two words for the relation comparison."""

from __future__ import annotations

from functools import lru_cache

from nltk.corpus import wordnet as wn


def synsets(word: str, pos: str | None = "n") -> list:
    return wn.synsets(word, pos=pos) if pos else wn.synsets(word)


def _ordered(synsets) -> list:
    """Candidates sorted by synset name, so the choice among them does not depend on
    the process's string-hash seed.
    """
    return sorted(synsets, key=lambda s: s.name())


def path_to_ancestor(synset, ancestor) -> list | None:
    """Hypernym chain from `synset` up to `ancestor`, inclusive; parents are tried in
    alphabetical order of synset name and the first chain reaching `ancestor` is used.
    """
    if synset == ancestor:
        return [synset]
    for parent in _ordered(synset.hypernyms() + synset.instance_hypernyms()):
        sub = path_to_ancestor(parent, ancestor)
        if sub:
            return [synset] + sub
    return None


def join_through_ancestor(synset1, synset2) -> list[str] | None:
    """Word path from synset1 up to the LCA and back down to synset2."""
    common = synset1.lowest_common_hypernyms(synset2)
    if not common:
        return None
    lca = _ordered(common)[0]
    up = path_to_ancestor(synset1, lca)
    down = path_to_ancestor(synset2, lca)
    if not up or not down:
        return None
    full = up + list(reversed(down))[1:]
    return [s.lemma_names()[0] for s in full]


def anchor(path: list[str], word1: str, word2: str) -> list[str]:
    """Replace the first and last node names by the two input words."""
    out = list(path)
    if out and out[0] != word1:
        out[0] = word1
    if out and out[-1] != word2:
        out[-1] = word2
    return out


@lru_cache(maxsize=100_000)
def min_height(word: str, pos: str = "n") -> int | None:
    """Shortest hypernym distance to a WordNet root. From `get_wordnet_min_height`."""
    options = wn.synsets(word, pos=pos)
    if not options:
        return None
    return min(min(len(p) for p in s.hypernym_paths()) for s in options)


def in_wordnet(word: str) -> bool:
    return bool(wn.synsets(word))
