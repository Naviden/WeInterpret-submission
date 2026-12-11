"""External corpus (20 Newsgroups) for the label-coherence (NPMI) records that the
relation-comparison driver writes; these records are not reported in the paper.

The corpus is content-hashed after preprocessing (lower-cased alphabetic tokens
of length >= 3), and every method fills the same label budget.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

MIN_TOKEN_LENGTH = 3


def preprocess(text: str) -> list[str]:
    """Fixed preprocessing: lowercase, alphabetic, length >= 3."""
    return [
        token
        for token in "".join(c.lower() if c.isalpha() else " " for c in text).split()
        if len(token) >= MIN_TOKEN_LENGTH
    ]


def lexicalize(label: str) -> list[str]:
    """Deterministic WordNet label -> corpus tokens.

    A sense-pair label `a|b` becomes the tokens of both sides. Underscores in
    WordNet lemmas mark multiword expressions (`domestic_dog`); each component
    is emitted, because a corpus written by humans rarely contains the
    underscored form. This is one fixed rule applied to every method equally.
    """
    tokens: list[str] = []
    for side in str(label).split("|"):
        for piece in side.strip().split("_"):
            cleaned = "".join(c.lower() for c in piece if c.isalpha())
            if len(cleaned) >= MIN_TOKEN_LENGTH:
                tokens.append(cleaned)
    return list(dict.fromkeys(tokens))


@dataclass
class ExternalCorpus:
    """Preprocessed documents plus the provenance needed to reproduce them."""

    name: str
    documents: list[list[str]]
    # "document_level": the whole document is one co-occurrence window;
    # an integer: a sliding window of that many tokens
    window: Any = "document_level"
    provenance: dict[str, Any] = field(default_factory=dict)
    _single: Counter = field(default_factory=Counter, repr=False)
    _joint: Counter = field(default_factory=Counter, repr=False)
    _n_windows: int = 0

    def __post_init__(self) -> None:
        for document in self.documents:
            for window in self._windows(document):
                tokens = set(window)
                if not tokens:
                    continue
                self._n_windows += 1
                self._single.update(tokens)
                ordered = sorted(tokens)
                for i, a in enumerate(ordered):
                    for b in ordered[i + 1:]:
                        self._joint[(a, b)] += 1

    def _windows(self, document: Sequence[str]) -> Iterable[Sequence[str]]:
        if self.window == "document_level" or (
            isinstance(self.window, int) and self.window <= 0
        ):
            yield document
            return
        for start in range(0, max(1, len(document) - self.window + 1)):
            yield document[start: start + self.window]

    @property
    def vocabulary(self) -> set[str]:
        return set(self._single)

    def npmi(self, a: str, b: str) -> float | None:
        if a == b or self._n_windows == 0:
            return None
        pa = self._single.get(a, 0) / self._n_windows
        pb = self._single.get(b, 0) / self._n_windows
        if pa == 0 or pb == 0:
            return None
        pab = self._joint.get(tuple(sorted((a, b))), 0) / self._n_windows
        if pab == 0:
            return -1.0
        return math.log(pab / (pa * pb)) / -math.log(pab)

    def describe(self) -> dict[str, Any]:
        return {
            **self.provenance,
            "n_documents": len(self.documents),
            "n_windows": self._n_windows,
            "window": self.window,
            "cooccurrence": (
                "document-level: two tokens co-occur if they appear in the same "
                "document" if self.window == "document_level"
                else f"sliding window of {self.window} tokens"
            ),
            "vocabulary_size": len(self._single),
            "min_token_length": MIN_TOKEN_LENGTH,
        }


def content_hash(documents: Sequence[Sequence[str]]) -> str:
    """Stable hash of the preprocessed corpus."""
    digest = hashlib.sha256()
    for document in documents:
        digest.update(("\x1f".join(document) + "\x1e").encode())
    return digest.hexdigest()


class CorpusNotAvailable(RuntimeError):
    """Raised when the corpus is not cached and downloading is not permitted."""


def is_20newsgroups_cached() -> bool:
    """Whether a fetch would hit the local cache rather than the network.

    scikit-learn caches this dataset as a single pickled archive
    (`20news-bydate_py3.pkz`); it only materialises the `20news_home` directory
    while extracting the raw download. Checking for the directory alone reported
    "not cached" for a corpus that was in fact present, which would make the
    driver refuse a perfectly good offline run. Both locations are accepted.
    """
    import os

    from sklearn.datasets import get_data_home

    home = get_data_home()
    return (
        os.path.exists(os.path.join(home, "20news-bydate_py3.pkz"))
        or os.path.isdir(os.path.join(home, "20news_home"))
    )


def load_20newsgroups(window: Any = "document_level", subset: str = "train",
                      allow_download: bool = False) -> ExternalCorpus:
    """The independent corpus. Never downloads implicitly.

    Publication readiness requires this to be prefetched and content-hashed
    first, so a run cannot silently pull a corpus whose contents then go
    unrecorded.
    """
    import sklearn

    if not allow_download and not is_20newsgroups_cached():
        raise CorpusNotAvailable(
            "20newsgroups is not in the local scikit-learn cache and implicit "
            "download is disabled. Prefetch it once:\n"
            '  python -c "from sklearn.datasets import fetch_20newsgroups; '
            "fetch_20newsgroups(subset='train', remove=('headers','footers','quotes'))\"\n"
            "then record its content hash with "
            "`python -m analysis.pin_external_corpus`."
        )
    from sklearn.datasets import fetch_20newsgroups

    raw = fetch_20newsgroups(
        subset=subset, remove=("headers", "footers", "quotes")
    )
    documents = [preprocess(text) for text in raw.data]
    documents = [d for d in documents if d]
    return ExternalCorpus(
        name="20newsgroups",
        documents=documents,
        window=window,
        provenance={
            "corpus": "20newsgroups",
            "subset": subset,
            "removed": ["headers", "footers", "quotes"],
            "content_sha256": content_hash(documents),
            "independent_of_wordnet": True,
            "preprocessing": "lowercase, alphabetic, len>=3",
            "sklearn_version": sklearn.__version__,
            "lexicalization": "split on '|' and '_', alphabetic, len>=3, dedup",
        },
    )


def synthetic_corpus(seed: int = 0, n_documents: int = 400) -> ExternalCorpus:
    """Deterministic stand-in corpus for tests.

    Marked synthetic so a test NPMI number can never be mistaken for the real
    external comparison.
    """
    rng = np.random.default_rng(seed)
    topics = [[f"tok{t}{i}" for i in range(8)] for t in range(6)]
    documents = []
    for _ in range(n_documents):
        topic = topics[int(rng.integers(len(topics)))]
        size = int(rng.integers(4, len(topic) + 1))
        documents.append(sorted(rng.choice(topic, size=size, replace=False).tolist()))
    return ExternalCorpus(
        name="synthetic",
        documents=documents,
        provenance={
            "corpus": "synthetic",
            "independent_of_wordnet": True,
            "evidence_tier": "synthetic_validation",
            "content_sha256": content_hash(documents),
            "seed": seed,
            "note": "TEST ONLY - not the external comparison corpus",
        },
    )


def coverage(labels: Iterable[str], corpus: ExternalCorpus) -> dict[str, Any]:
    """Which labels lexicalize to tokens the corpus actually contains.

    Reported rather than silently dropped: an NPMI computed over only the
    observed subset is a different estimand from one over all labels, and the
    difference must be visible.
    """
    labels = list(labels)
    vocabulary = corpus.vocabulary
    observed, missing, no_tokens = [], [], []
    for label in labels:
        tokens = lexicalize(label)
        if not tokens:
            no_tokens.append(label)
        elif any(token in vocabulary for token in tokens):
            observed.append(label)
        else:
            missing.append(label)
    total = len(labels) or 1
    return {
        "n_labels": len(labels),
        "n_observed": len(observed),
        "n_missing_from_corpus": len(missing),
        "n_unlexicalizable": len(no_tokens),
        "label_coverage": len(observed) / total,
        "missing_examples": sorted(missing)[:10],
    }


def label_npmi(label: str, corpus: ExternalCorpus) -> float | None:
    """Mean pairwise NPMI among a label's own lexicalized tokens."""
    tokens = [t for t in lexicalize(label) if t in corpus.vocabulary]
    if len(tokens) < 2:
        return None
    values = [
        v
        for i, a in enumerate(tokens)
        for b in tokens[i + 1:]
        if (v := corpus.npmi(a, b)) is not None
    ]
    return float(sum(values) / len(values)) if values else None


# -- conditional assignment-quality comparison ----------------------------
#
# The secondary NPMI table is NOT "which method finds better labels" - it is
# "given an identical structural budget, which assignment of that budget scores
# better". Every method gets the same active-dimension coverage, the same
# labels-per-dimension counts, and the same relation-label multiset; only the
# assignment differs. Without that, a method wins by labelling more dimensions
# or by using more frequent labels.


@dataclass
class StructuralBudget:
    """Row and column capacities every method must satisfy exactly."""

    dimensions: tuple[int, ...]          # which dimensions are active
    labels_per_dimension: dict[int, int]  # row capacity
    label_multiset: Counter               # column capacity

    @classmethod
    def from_mapping(cls, mapping) -> "StructuralBudget":
        covered = tuple(mapping.covered_dims)
        return cls(
            dimensions=covered,
            labels_per_dimension={d: len(mapping.labels[d]) for d in covered},
            label_multiset=Counter(
                name for d in covered for name, _ in mapping.labels[d]
            ),
        )

    @property
    def total_assignments(self) -> int:
        return sum(self.labels_per_dimension.values())

    def matches(self, other: "StructuralBudget") -> dict[str, bool]:
        return {
            "coverage_matches": set(self.dimensions) == set(other.dimensions),
            "labels_per_dimension_matches":
                self.labels_per_dimension == other.labels_per_dimension,
            "label_multiset_matches": self.label_multiset == other.label_multiset,
            "total_assignments_matches":
                self.total_assignments == other.total_assignments,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_active_dimensions": len(self.dimensions),
            "total_assignments": self.total_assignments,
            "n_distinct_labels": len(self.label_multiset),
            "max_label_frequency": max(self.label_multiset.values())
            if self.label_multiset else 0,
        }


def assign_under_budget(scores: dict, budget: StructuralBudget, *,
                        randomize: bool = False, seed: int = 0) -> dict:
    """Fill the budget from a method's own score matrix.

    Each active dimension takes exactly its allotted number of labels, and each
    label is used exactly its allotted number of times. A greedy pass over
    (score, dimension, label) in deterministic order maximises the method's own
    score subject to both margins.

    `randomize=True` preserves both margins but ignores the scores - the
    matched_random control for this table.
    """
    remaining_label = Counter(budget.label_multiset)
    remaining_dim = dict(budget.labels_per_dimension)
    candidates = []
    rng = np.random.default_rng(seed) if randomize else None

    for dim in budget.dimensions:
        for label in remaining_label:
            value = (
                float(rng.random()) if randomize
                else float(scores.get(dim, {}).get(label, 0.0))
            )
            candidates.append((-value, dim, label))
    candidates.sort()

    assignment: dict[int, list[str]] = {d: [] for d in budget.dimensions}
    for _negated, dim, label in candidates:
        if remaining_dim.get(dim, 0) <= 0 or remaining_label.get(label, 0) <= 0:
            continue
        if label in assignment[dim]:
            continue
        assignment[dim].append(label)
        remaining_dim[dim] -= 1
        remaining_label[label] -= 1

    # repair any dimension left short by the greedy pass, so every method fills
    # the same budget
    _repair_budget(assignment, remaining_dim, remaining_label)

    filled = Counter(x for labels in assignment.values() for x in labels)
    if (filled != budget.label_multiset
            or {d: len(v) for d, v in assignment.items()}
            != budget.labels_per_dimension):
        raise ValueError(
            "structural budget could not be satisfied: no assignment gives every "
            "dimension its allotted number of distinct labels. This happens when "
            "some label must appear more often than there are dimensions."
        )
    return assignment


def _repair_budget(assignment: dict[int, list[str]],
                   remaining_dim: dict[int, int],
                   remaining_label: Counter) -> None:
    """Fill stranded capacity, preserving both margins exactly.

    Places the scarcest-to-place labels first (largest remaining multiplicity),
    which is the standard construction for a bipartite degree-constrained
    subgraph and succeeds whenever one exists. When a label can only go into
    dimensions that already hold it, one element is moved aside to make room -
    a swap, so neither margin changes.
    """
    guard = sum(remaining_dim.values()) * (len(assignment) + 1) + 1
    while any(count > 0 for count in remaining_dim.values()) and guard > 0:
        guard -= 1
        label = max(
            (label for label, count in remaining_label.items() if count > 0),
            key=lambda label: (remaining_label[label], label),
            default=None,
        )
        if label is None:
            break
        open_dims = [d for d, count in sorted(remaining_dim.items())
                     if count > 0 and label not in assignment[d]]
        if open_dims:
            dim = open_dims[0]
            assignment[dim].append(label)
            remaining_dim[dim] -= 1
            remaining_label[label] -= 1
            continue

        # Every dimension with room already holds `label`. Move some other
        # label out of a full dimension that can accept `label`, into the
        # dimension with room.
        short = next(d for d, count in sorted(remaining_dim.items()) if count > 0)
        for donor in sorted(assignment):
            if donor == short or label in assignment[donor]:
                continue
            movable = next((x for x in sorted(assignment[donor])
                            if x not in assignment[short]), None)
            if movable is None:
                continue
            assignment[donor].remove(movable)
            assignment[donor].append(label)
            assignment[short].append(movable)
            remaining_dim[short] -= 1
            remaining_label[label] -= 1
            break
        else:
            break
