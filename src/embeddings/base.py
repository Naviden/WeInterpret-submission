"""Embedding models behind one interface.

Every model - sentence-transformer, static, transformed, or a fixed matrix used
in tests - exposes `name`, `n_dims` and `encode(words) -> (n, d) array`. Rows for
words the model cannot represent are NaN rather than zero, so that "unknown" is
distinguishable from "the origin".

Heavy dependencies (torch, sentence-transformers, gensim) are imported lazily
inside the concrete classes, so importing this package costs nothing and the
pipeline can be exercised with `ArrayModel` alone.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class BaseEmbeddingModel:
    """Convenience base: caches per-word vectors and implements `encode`."""

    name: str = "base"

    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray | None] = {}

    @property
    def n_dims(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def _encode_one(self, word: str) -> np.ndarray | None:
        """Return the vector for `word`, or None if out of vocabulary."""
        raise NotImplementedError

    def encode(self, words: Sequence[str]) -> np.ndarray:
        out = np.full((len(words), self.n_dims), np.nan, dtype=float)
        for i, word in enumerate(words):
            if word not in self._cache:
                try:
                    self._cache[word] = self._encode_one(word)
                except Exception:
                    self._cache[word] = None
            vector = self._cache[word]
            if vector is not None:
                out[i] = vector
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, n_dims={self.n_dims})"


class ArrayModel(BaseEmbeddingModel):
    """A model backed by an in-memory word -> vector table."""

    def __init__(self, vectors: dict[str, np.ndarray], name: str = "array"):
        super().__init__()
        if not vectors:
            raise ValueError("ArrayModel needs at least one vector")
        self.name = name
        self._vectors = {w: np.asarray(v, dtype=float) for w, v in vectors.items()}
        sizes = {v.shape[-1] for v in self._vectors.values()}
        if len(sizes) != 1:
            raise ValueError(f"inconsistent embedding widths: {sorted(sizes)}")
        self._n_dims = sizes.pop()

    @property
    def n_dims(self) -> int:
        return self._n_dims

    @property
    def vocabulary(self) -> list[str]:
        return sorted(self._vectors)

    def _encode_one(self, word: str) -> np.ndarray | None:
        return self._vectors.get(word)

    def as_matrix(self, words: Sequence[str] | None = None) -> tuple[list[str], np.ndarray]:
        """(words, matrix) in a stable order - the form transformations act on."""
        keys = list(words) if words is not None else self.vocabulary
        return keys, np.vstack([self._vectors[w] for w in keys])

    @classmethod
    def from_matrix(
        cls, words: Sequence[str], matrix: np.ndarray, name: str = "array"
    ) -> "ArrayModel":
        if len(words) != len(matrix):
            raise ValueError(f"{len(words)} words but {len(matrix)} rows")
        return cls({w: matrix[i] for i, w in enumerate(words)}, name=name)


def materialize(model, words: Sequence[str], name: str | None = None) -> ArrayModel:
    """Freeze any model's vectors for `words` into an ArrayModel; out-of-vocabulary
    words are dropped.
    """
    matrix = model.encode(list(words))
    keep = ~np.isnan(matrix).any(axis=1)
    kept_words = [w for w, ok in zip(words, keep) if ok]
    if not kept_words:
        raise ValueError(f"model {model.name!r} covered none of the {len(words)} words")
    return ArrayModel.from_matrix(kept_words, matrix[keep], name=name or model.name)
