"""Task-conditioned discovery vocabulary for Experiment 6.

The frozen general-purpose vocabulary of Experiments 2-5 covers 6.4% of the
downstream class concepts on average, and 0% for `joy` and `anger`. No WordNet
path in a generic discovery run traverses those concepts, so a generic mapping
cannot be interrogated for them at all. That coverage failure is preserved as a
finding in `docs/downstream_validation/generic_vocabulary_coverage.json`; this
module does not hide it.

The vocabulary built here is therefore TASK-CONDITIONED, and Experiment 6
answers the narrower question it supports: given an a priori task-concept
specification, do task-conditioned WeInterpret dimensions cause class-specific
downstream effects? A positive result is task-conditioned evidence, never
evidence that a generic mapping transfers automatically.

Construction uses class names, the already-frozen synsets and WordNet only. No
dataset text, class frequency, classifier weight, validation score or test
outcome participates - a test enforces that.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

MAX_ANCHORS_PER_CLASS = 20
VOCABULARY_SIZE = 500
POLICY = {
    "max_anchors_per_class": MAX_ANCHORS_PER_CLASS,
    "vocabulary_size": VOCABULARY_SIZE,
    "anchor_order": ["canonical terms", "direct synset lemmas",
                     "expanded names by (relation depth, synset id, lemma)"],
    "remainder_source": "the frozen 2,000-lemma pool, excluding anchors",
    "uses_dataset_text": False,
    "uses_class_frequencies": False,
    "uses_classifier_weights": False,
    "uses_validation_or_test_outcomes": False,
}


POLICY_POS_EXTENDED = {
    **POLICY,
    "anchor_order": ["canonical terms", "direct synset lemmas",
                     "derived non-noun forms by (synset id, lemma)",
                     "expanded names by (relation depth, synset id, lemma)"],
    "derived_non_noun_forms": True,
    "remainder_source": "the frozen part-of-speech-extended frame, excluding anchors",
}


def policy_hash(policy: dict | None = None) -> str:
    return hashlib.sha256(
        json.dumps(policy or POLICY, sort_keys=True).encode()).hexdigest()


def derived_non_noun_forms(identifier: str) -> list[str]:
    """Verb, adjective and adverb names WordNet links to a noun synset.

    Candidates: derivationally related non-noun forms of the synset's lemmas, and
    adjectives whose `attributes()` point back at it (happiness.n.01 -> happy).

    `attributes()` links a noun to BOTH poles of an adjective scale, so
    happiness.n.01 also yields `unhappy` and fear.n.01 yields `unafraid`. Any two
    candidates that are WordNet antonyms of each other are therefore resolved:
    keep the one derivationally related to a lemma of this synset; if both or
    neither are, drop both. WordNet links only, no word lists. Sorted names.
    """
    from nltk.corpus import wordnet as wn

    synset = wn.synset(identifier)
    own = set(synset.lemmas())
    candidates: dict[str, set] = {}
    derivational: set[str] = set()
    for lemma in own:
        for related in lemma.derivationally_related_forms():
            if related.synset().pos() != "n":
                candidates.setdefault(related.name(), set()).add(related)
                derivational.add(related.name())
    for adjective in synset.attributes():
        if adjective.pos() in ("a", "s"):
            for lemma in adjective.lemmas():
                candidates.setdefault(lemma.name(), set()).add(lemma)
                if any(r in own for r in lemma.derivationally_related_forms()):
                    derivational.add(lemma.name())

    drop: set[str] = set()
    names = sorted(candidates)
    for i, a in enumerate(names):
        antonyms_a = {x.name() for l in candidates[a] for x in l.antonyms()}
        for b in names[i + 1:]:
            antonyms_b = {x.name() for l in candidates[b] for x in l.antonyms()}
            if b in antonyms_a or a in antonyms_b:
                keep_a, keep_b = a in derivational, b in derivational
                if keep_a == keep_b:
                    drop.update((a, b))
                else:
                    drop.add(b if keep_a else a)
    return sorted(set(names) - drop)


def class_anchors(cls: dict, relations: list[str],
                  limit: int = MAX_ANCHORS_PER_CLASS,
                  include_derived_forms: bool = False) -> dict[str, Any]:
    """Up to `limit` anchors for one class, in the frozen deterministic order.

    1. canonical terms, as declared;
    2. lemma names of the class's own frozen synsets;
    3. names reachable through the approved relation types, ordered by relation
       depth, then synset identifier, then lemma.

    Order is total and data-independent, so the same specification always yields
    the same anchors.
    """
    from nltk.corpus import wordnet as wn

    declared_terms, declared_synsets = [], []
    if cls.get("terms"):
        declared_terms = list(cls["terms"])
        declared_synsets = list(cls["synsets"])
    else:
        for family in cls["concept_families"]:
            declared_terms += list(family["terms"])
            declared_synsets += list(family["synsets"])

    ordered, seen = [], set()

    def take(name: str, source: str) -> None:
        if name and name not in seen:
            seen.add(name)
            ordered.append({"anchor": name, "source": source})

    for term in declared_terms:                       # 1. canonical terms
        take(str(term), "canonical_term")

    tier_two = []
    for identifier in declared_synsets:               # 2. direct synset lemmas
        try:
            synset = wn.synset(identifier)
        except Exception:
            continue
        for lemma in sorted(l.name() for l in synset.lemmas()):
            tier_two.append((identifier, lemma))
    for identifier, lemma in sorted(tier_two, key=lambda x: (x[0], x[1])):
        take(lemma, f"synset_lemma:{identifier}")

    if include_derived_forms:                         # 2b. derived non-noun forms
        derived = []
        for identifier in declared_synsets:
            try:
                derived += [(identifier, name) for name in derived_non_noun_forms(identifier)]
            except Exception:
                continue
        for identifier, name in sorted(derived):
            take(name, f"derived_form:{identifier}")

    tier_three = []                                   # 3. expanded names
    for depth, kind in enumerate(relations):
        for identifier in declared_synsets:
            try:
                synset = wn.synset(identifier)
            except Exception:
                continue
            accessor = getattr(synset, kind + "s", None) or getattr(synset, kind, None)
            if accessor is None:
                raise AttributeError(
                    f"WordNet Synset has no relation accessor for {kind!r}")
            for neighbour in accessor():
                for lemma in sorted(l.name() for l in neighbour.lemmas()):
                    tier_three.append((depth, neighbour.name(), lemma, kind))
    for _depth, synset_name, lemma, kind in sorted(
            tier_three, key=lambda x: (x[0], x[1], x[2])):
        take(lemma, f"expanded:{kind}:{synset_name}")

    retained = ordered[:limit]
    return {
        "class": cls["canonical_name"],
        "requested": limit,
        "available": len(ordered),
        "retained": [row["anchor"] for row in retained],
        "sources": {row["anchor"]: row["source"] for row in retained},
        "n_retained": len(retained),
    }


def build(spec: dict, pool: list[str], *, seed: int = 20260814,
          size: int = VOCABULARY_SIZE,
          limit: int = MAX_ANCHORS_PER_CLASS,
          include_derived_forms: bool = False) -> dict[str, Any]:
    """The frozen 500-word task-conditioned discovery vocabulary.

    Anchors first, deduplicated with class membership preserved, then the
    remainder drawn deterministically from the original 2,000-lemma pool.
    """
    import numpy as np

    per_class, membership = {}, {}
    for dataset, payload in sorted(spec["datasets"].items()):
        for cls in payload["classes"]:
            report = class_anchors(cls, list(spec["relations"]), limit,
                                   include_derived_forms=include_derived_forms)
            key = f"{dataset}|{cls['canonical_name']}"
            per_class[key] = report
            for anchor in report["retained"]:
                membership.setdefault(anchor, []).append(key)

    anchors = sorted(membership)
    shared = {a: c for a, c in membership.items() if len(c) > 1}
    remainder_pool = [w for w in sorted(set(pool)) if w not in set(anchors)]
    n_remainder = max(0, size - len(anchors))
    if n_remainder > len(remainder_pool):
        raise ValueError(
            f"pool has {len(remainder_pool)} usable words, need {n_remainder}")
    rng = np.random.default_rng(seed)
    picks = rng.permutation(len(remainder_pool))[:n_remainder]
    remainder = sorted(remainder_pool[int(i)] for i in picks)
    vocabulary = sorted(set(anchors) | set(remainder))

    return {
        "vocabulary": vocabulary,
        "n_vocabulary": len(vocabulary),
        "anchors": anchors,
        "n_anchors": len(anchors),
        "per_class": per_class,
        "shared_anchors": shared,
        "n_shared_anchors": len(shared),
        "remainder": remainder,
        "n_remainder": len(remainder),
        "seed": seed,
        "vocabulary_sha256": hashlib.sha256(
            "\x1f".join(vocabulary).encode()).hexdigest(),
        "policy": POLICY_POS_EXTENDED if include_derived_forms else POLICY,
        "policy_sha256": policy_hash(POLICY_POS_EXTENDED if include_derived_forms else POLICY),
        "task_conditioned": True,
        "scope_note": (
            "TASK-CONDITIONED vocabulary. A positive downstream result is "
            "task-conditioned evidence, not evidence that a generic WeInterpret "
            "mapping transfers automatically."),
    }


def resample_remainder(built: dict, pool: list[str], *, seed: int) -> list[str]:
    """A stability sample: anchors fixed, only the random remainder redrawn.

    Stability measured this way is explicitly CONDITIONAL ON FIXED ANCHORS. It
    asks whether a class's dimensions survive a change of surrounding
    vocabulary, not whether the anchors themselves are recoverable.
    """
    import numpy as np

    anchors = set(built["anchors"])
    remainder_pool = [w for w in sorted(set(pool)) if w not in anchors]
    n_remainder = built["n_vocabulary"] - len(anchors)
    rng = np.random.default_rng(seed)
    picks = rng.permutation(len(remainder_pool))[:n_remainder]
    return sorted(set(anchors) | {remainder_pool[int(i)] for i in picks})
