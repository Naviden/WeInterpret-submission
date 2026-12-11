"""Transformed interpretable spaces as embedding models: SPINE and POLAR.

A `TransformedModel` wraps a base model and re-expresses every vector in the
coordinates of a space whose dimensions are claimed to be interpretable:

* ``spine:<base>``  the k-sparse denoising autoencoder of Subramanian et al.
  (2018); the coordinates are its hidden units;
* ``polar:<base>``  the antonym axes of Mathew et al. (2020); the coordinates
  are least-squares projections on the selected axes.

The transformation is fitted once per base model on an unlabelled vocabulary
(no sense, pair or relation enters the fit), then applied to whatever words an
experiment asks for. Out-of-vocabulary rows stay NaN as in every other model.
Fitted transforms are stored in ``data/fitted_spaces``; when a file for the
requested model, vocabulary and settings is present it is loaded instead of
refitting, so every run uses the same space.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Sequence

import numpy as np

from src import config
from src.embeddings.base import BaseEmbeddingModel

SPACES = ("spine", "polar")

SPINE_DEFAULTS = {"hidden": 1000, "rho": 0.15, "lambda_asl": 1.0, "lambda_psl": 1.0, "epochs": 20,
                  "batch_size": 512, "learning_rate": 1e-3, "noise": 0.2, "seed": 0}
POLAR_DEFAULTS = {"n_axes": 500, "selection": "variance", "seed": 0}


def parse_name(name: str) -> tuple[str, str] | None:
    """``"spine:all-mpnet-base-v2"`` -> ``("spine", "all-mpnet-base-v2")``; None for plain names."""
    if ":" not in name:
        return None
    space, base = name.split(":", 1)
    if space not in SPACES or not base:
        raise ValueError(f"unknown transformed space in {name!r}; expected one of {SPACES}")
    return space, base


def load_fit_vocabulary(path: str) -> list[str]:
    """The unlabelled vocabulary a space is fitted on: a JSON list, or a dict with a ``universe`` key."""
    full = path if os.path.isabs(path) else os.path.join(config.PROJECT_ROOT, path)
    with open(full, encoding="utf-8") as fh:
        payload = json.load(fh)
    words = payload["universe"] if isinstance(payload, dict) else payload
    if not words:
        raise ValueError(f"empty fit vocabulary in {path}")
    return [str(w) for w in words]


def _digest(words: Sequence[str]) -> str:
    return hashlib.sha256("\x1f".join(words).encode()).hexdigest()[:16]


def _cache_dir() -> str:
    """Fitted SPINE and POLAR transforms (shipped with the repository)."""
    path = os.path.join(config.PROJECT_ROOT, "data", "fitted_spaces")
    os.makedirs(path, exist_ok=True)
    return path


def _encoding_cache_dir() -> str:
    """Base-model encodings of the fit vocabulary, needed only to refit a space."""
    path = os.path.join(config.CACHE_PATH, "fit_encodings")
    os.makedirs(path, exist_ok=True)
    return path


def base_encodings(base, words: Sequence[str], cache: bool = True) -> np.ndarray:
    """Encode the fit vocabulary with the base model, cached by (model, vocabulary digest)."""
    path = os.path.join(_encoding_cache_dir(), f"{base.name.replace('/', '--')}__{_digest(words)}.npy")
    if cache and os.path.exists(path):
        return np.load(path)
    matrix = base.encode(list(words))
    keep = ~np.isnan(matrix).any(axis=1)
    if not keep.all():
        matrix = matrix[keep]
    if cache:
        np.save(path, matrix.astype(np.float32))
    return matrix


class TransformedModel(BaseEmbeddingModel):
    """SPINE or POLAR coordinates of a base model."""

    def __init__(self, space: str, base, fit_words: Sequence[str], settings: dict[str, Any] | None = None,
                 cache: bool = True):
        super().__init__()
        if space not in SPACES:
            raise ValueError(f"unknown space {space!r}")
        self.space, self.base = space, base
        self.name = f"{space}:{base.name}"
        self.settings = {**(SPINE_DEFAULTS if space == "spine" else POLAR_DEFAULTS), **(settings or {})}
        self.fit_digest = _digest(fit_words)
        self.n_fit_words = len(fit_words)
        self._transform = None
        self.report: dict[str, Any] = {}
        self._fit(list(fit_words), cache)

    # -- fitting -----------------------------------------------------------

    def _key(self) -> str:
        blob = json.dumps(self.settings, sort_keys=True)
        return f"{self.space}__{self.base.name.replace('/', '--')}__{self.fit_digest}__{hashlib.sha256(blob.encode()).hexdigest()[:12]}"

    def _fit(self, words: list[str], cache: bool) -> None:
        path = os.path.join(_cache_dir(), self._key() + ".npz")
        if cache and os.path.exists(path):
            self._load_transform(np.load(path, allow_pickle=True))
            return
        matrix = base_encodings(self.base, words, cache)
        if self.space == "spine":
            from src.baselines.spine import Spine, SpineConfig
            spine = Spine(SpineConfig(**self.settings)).fit(matrix)
            self._transform = spine
            self.report = {"fit_words": len(words), **spine.sparsity_report(matrix), "history_last": spine.history[-1]}
            payload = {"encoder_weight": spine.encoder_weight, "encoder_bias": spine.encoder_bias,
                       "mean": spine.mean, "std": spine.std, "report": json.dumps(self.report)}
        else:
            from src.baselines.polar import Polar, PolarConfig, wordnet_antonym_pairs
            pairs = wordnet_antonym_pairs()
            antonym_words = sorted({w for p in pairs for w in p})
            emb = self.base.encode(antonym_words)
            index = {w: i for i, w in enumerate(antonym_words)}
            ok = [p for p in pairs if not np.isnan(emb[index[p[0]]]).any() and not np.isnan(emb[index[p[1]]]).any()]
            vectors = np.stack([np.stack([emb[index[a]], emb[index[b]]]) for a, b in ok])
            polar = Polar(PolarConfig(**self.settings)).fit(vectors, ok, matrix)
            self._transform = polar
            self.report = {"fit_words": len(words), "antonym_pairs": len(ok), "n_axes": int(polar.axes.shape[0]),
                           "example_axes": polar.pairs[:10]}
            payload = {"axes": polar.axes, "projection": polar.projection,
                       "pairs": np.array([f"{a}\t{b}" for a, b in polar.pairs]), "report": json.dumps(self.report)}
        if cache:
            np.savez(path, **payload)

    def _load_transform(self, saved) -> None:
        self.report = json.loads(str(saved["report"]))
        if self.space == "spine":
            from src.baselines.spine import Spine, SpineConfig
            spine = Spine(SpineConfig(**self.settings))
            spine.encoder_weight, spine.encoder_bias = saved["encoder_weight"], saved["encoder_bias"]
            spine.mean, spine.std = saved["mean"], saved["std"]
            self._transform = spine
        else:
            from src.baselines.polar import Polar, PolarConfig
            polar = Polar(PolarConfig(**self.settings))
            polar.axes, polar.projection = saved["axes"], saved["projection"]
            polar.pairs = [tuple(s.split("\t")) for s in saved["pairs"].tolist()]
            self._transform = polar

    # -- the model interface -------------------------------------------------

    @property
    def n_dims(self) -> int:
        return int(self.settings["hidden"]) if self.space == "spine" else int(self._transform.axes.shape[0])

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self._transform.transform(matrix), dtype=float)

    def encode(self, words: Sequence[str]) -> np.ndarray:
        words = list(words)
        base = self.base.encode(words)
        out = np.full((len(words), self.n_dims), np.nan, dtype=float)
        keep = ~np.isnan(base).any(axis=1)
        if keep.any():
            out[keep] = self.transform(base[keep])
        return out

    def _encode_one(self, word: str) -> np.ndarray | None:
        row = self.encode([word])[0]
        return None if np.isnan(row).any() else row

    def describe(self) -> dict[str, Any]:
        return {"space": self.space, "base": self.base.name, "n_dims": self.n_dims, "settings": self.settings,
                "fit_vocabulary_digest": self.fit_digest, "n_fit_words": self.n_fit_words, **self.report}
