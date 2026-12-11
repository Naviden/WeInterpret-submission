"""Sentence-transformer and static embedding models, and the `spine:`/`polar:`
transformed spaces, behind one `load(name)` entry point.
"""

from __future__ import annotations

import os
import shelve
from typing import Sequence

import numpy as np

from src import config
from src.embeddings.base import BaseEmbeddingModel

SENTENCE_TRANSFORMER_MODELS = (
    "all-mpnet-base-v2",
    "all-distilroberta-v1",
    "all-MiniLM-L12-v2",
    "all-MiniLM-L6-v2",
    "multi-qa-mpnet-base-dot-v1",
    "paraphrase-MiniLM-L6-v2",
)

STATIC_MODELS = ("word2vec", "fasttext", "glove")


class DiskCache:
    """A shelve-backed word -> vector cache, namespaced by model name."""

    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(config.CACHE_PATH, "embeddings")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def get(self, model_name: str, word: str) -> np.ndarray | None:
        try:
            with shelve.open(self.path) as store:
                value = store.get(f"{model_name}::{word}")
        except Exception:
            return None
        return None if value is None else np.asarray(value, dtype=float)

    def put(self, model_name: str, word: str, vector: np.ndarray) -> None:
        try:
            with shelve.open(self.path) as store:
                store[f"{model_name}::{word}"] = np.asarray(vector, dtype=float)
        except Exception:
            pass  # a cache miss must never break a run


class SentenceTransformerModel(BaseEmbeddingModel):
    """Wraps a sentence-transformers model. Imports torch lazily."""

    def __init__(self, name: str, device: str = "cpu", cache: DiskCache | None = None):
        super().__init__()
        self.name = name
        self.device = device
        self.cache = cache
        self._model = None
        self._n_dims: int | None = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    @property
    def n_dims(self) -> int:
        if self._n_dims is None:
            self._n_dims = int(self._load().get_sentence_embedding_dimension())
        return self._n_dims

    def _encode_one(self, word: str) -> np.ndarray | None:
        if self.cache is not None:
            hit = self.cache.get(self.name, word)
            if hit is not None:
                return hit
        vector = np.asarray(self._load().encode(word), dtype=float)
        if self.cache is not None:
            self.cache.put(self.name, word, vector)
        return vector

    def encode(self, words: Sequence[str]) -> np.ndarray:
        """Batch through the underlying model, honouring the cache."""
        words = list(words)
        missing = [
            w
            for w in dict.fromkeys(words)
            if w not in self._cache
            and (self.cache is None or self.cache.get(self.name, w) is None)
        ]
        if missing:
            vectors = self._load().encode(missing)
            for word, vector in zip(missing, np.asarray(vectors, dtype=float)):
                self._cache[word] = vector
                if self.cache is not None:
                    self.cache.put(self.name, word, vector)
        return super().encode(words)


class StaticModel(BaseEmbeddingModel):
    """word2vec / fasttext / glove via gensim or torchtext. Imports lazily."""

    def __init__(self, name: str):
        super().__init__()
        if name not in STATIC_MODELS:
            raise ValueError(f"unknown static model {name!r}; expected one of {STATIC_MODELS}")
        self.name = name
        self._vectors = None

    def _load(self):
        if self._vectors is not None:
            return self._vectors
        if self.name == "glove":
            # torchtext is archived; only this branch needs it.
            import torchtext

            self._vectors = torchtext.vocab.GloVe(name="6B", dim=100)
        else:
            import gensim.downloader as api

            self._vectors = api.load(
                "word2vec-google-news-300"
                if self.name == "word2vec"
                else "fasttext-wiki-news-subwords-300"
            )
        return self._vectors

    @property
    def n_dims(self) -> int:
        return 100 if self.name == "glove" else 300

    def _encode_one(self, word: str) -> np.ndarray | None:
        vectors = self._load()
        if self.name == "glove":
            if word not in vectors.stoi:
                return None
            return np.asarray(vectors[word], dtype=float)
        if word not in vectors:
            return None
        return np.asarray(vectors[word], dtype=float)


def load(name: str, **kwargs) -> BaseEmbeddingModel:
    """Build a model by name. The single entry point configs refer to.

    ``spine:<base>`` and ``polar:<base>`` build a `TransformedModel` on top of
    the base model; `kwargs` then carry ``fit_vocabulary`` (path) and the
    space's settings under ``spine`` / ``polar``.
    """
    from src.embeddings import transformed

    parsed = transformed.parse_name(name)
    if parsed is not None:
        space, base_name = parsed
        fit_vocabulary = kwargs.pop("fit_vocabulary", None)
        if fit_vocabulary is None:
            raise ValueError(f"{name!r} needs a fit_vocabulary (an unlabelled word list) to fit the space on")
        settings = kwargs.pop(space, None) or {}
        for other in transformed.SPACES:
            kwargs.pop(other, None)
        words = fit_vocabulary if isinstance(fit_vocabulary, (list, tuple)) else transformed.load_fit_vocabulary(str(fit_vocabulary))
        return transformed.TransformedModel(space, load(base_name, **kwargs), words, settings)
    if name in STATIC_MODELS:
        return StaticModel(name)
    return SentenceTransformerModel(name, **kwargs)


ALL_MODELS = SENTENCE_TRANSFORMER_MODELS + STATIC_MODELS
