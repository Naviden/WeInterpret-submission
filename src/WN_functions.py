"""WordNet path between two words, as used by the mapping pipeline."""

from nltk.corpus import wordnet as wn


def get_path_to_ancestor(synset, ancestor):
    """The shortest hypernym path from `synset` up to `ancestor`, inclusive."""
    paths = synset.hypernym_paths()
    valid_paths = []
    for path in paths:
        if ancestor in path:
            idx = path.index(ancestor)
            valid_paths.append(list(reversed(path[idx:])))
    if not valid_paths:
        return None
    valid_paths.sort(key=len)
    return valid_paths[0]


def path_between_words_fallback(word1, word2):
    """Path between two words through their lowest common hypernym.

    Sense pairs are tried in WordNet's order (all parts of speech); the first pair
    with a lowest common hypernym is used, taking the first hypernym NLTK returns.
    Each side follows its shortest hypernym path to that hypernym. Nodes are named
    by their synset's first lemma and the two ends by the input words. Returns
    None when no sense pair has a common hypernym.
    """
    synsets1 = wn.synsets(word1)
    synsets2 = wn.synsets(word2)

    for s1 in synsets1:
        for s2 in synsets2:
            common_hypernyms = s1.lowest_common_hypernyms(s2)
            if common_hypernyms:
                lca = common_hypernyms[0]
                path1 = get_path_to_ancestor(s1, lca)
                path2 = get_path_to_ancestor(s2, lca)
                if path1 and path2:
                    path2_down = list(reversed(path2))
                    full_synset_path = path1 + path2_down[1:]
                    full_word_path = [syn.lemma_names()[0] for syn in full_synset_path]
                    if full_word_path[0] != word1:
                        full_word_path[0] = word1
                    if full_word_path[-1] != word2:
                        full_word_path[-1] = word2
                    return full_word_path
    return None
