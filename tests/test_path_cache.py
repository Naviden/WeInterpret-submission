"""The WordNet path cache returns exactly what the uncached strategy returns, and
exposes the strategy's `path(w1, w2)` method.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.vocabulary import sample_words
from src.embeddings.base import ArrayModel
from src.senses import cache as sense_cache
from src.senses.strategies import MostFrequentSense
from src.weinterpret import core


@pytest.fixture
def cache_file(tmp_path):
    return str(tmp_path / "paths.sqlite")


def test_path_method_is_not_shadowed_by_the_storage_attribute(cache_file):
    wrapped = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    assert callable(wrapped.path), "`path` must remain a method, not a string"
    assert isinstance(wrapped.cache_path, str)
    assert wrapped.path("dog", "cat")


def test_cache_returns_identical_paths_to_the_uncached_strategy(cache_file):
    base = MostFrequentSense()
    wrapped = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    words = sample_words(n_words=20, pool_size=300, mode="random", seed=42)
    for a, b in zip(words, words[1:]):
        assert wrapped.path(a, b) == base.path(a, b)


def test_hits_and_misses_are_counted(cache_file):
    wrapped = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    wrapped.path("dog", "cat")
    assert wrapped.stats() == {
        "cache_entries": 1, "cache_hits": 0, "cache_misses": 1, "cache_hit_rate": 0.0
    }
    wrapped.path("dog", "cat")
    assert wrapped.stats()["cache_hits"] == 1


def test_cache_survives_a_restart(cache_file):
    first = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    expected = first.path("dog", "cat")
    first.close()

    second = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    assert second.stats()["cache_entries"] == 1
    assert second.path("dog", "cat") == expected
    assert second.stats()["cache_misses"] == 0, "restart must not recompute"


def test_absent_paths_are_cached_too(cache_file):
    """A failed search costs as much as a successful one; don't repeat it."""

    class NeverFinds:
        name = "never"

        def path(self, a, b):
            return None

    wrapped = sense_cache.wrap(NeverFinds(), path=cache_file)
    assert wrapped.path("a", "b") is None
    assert wrapped.path("a", "b") is None
    assert wrapped.stats()["cache_misses"] == 1


def test_pipeline_output_is_identical_with_and_without_the_cache(cache_file):
    """The end-to-end guarantee: caching changes speed, not results."""
    words = sample_words(n_words=40, pool_size=500, mode="random", seed=42)
    rng = np.random.default_rng(0)
    model = ArrayModel({w: rng.normal(size=32) for w in words}, name="syn")
    cfg = core.WeInterpretConfig(min_count=2, tie_tolerance=1e-12)

    plain = core.run(words, model, MostFrequentSense(), cfg)
    cached = core.run(
        words, model, sense_cache.wrap(MostFrequentSense(), path=cache_file), cfg
    )

    assert cached.mapping.labels == plain.mapping.labels
    assert cached.stats["n_pairs_with_path"] == plain.stats["n_pairs_with_path"]
    assert cached.stats["n_pairs_with_path"] > 0, "the cached strategy must still find paths"


def test_cache_does_not_leak_into_the_record_identity(cache_file):
    """A cached and an uncached run are the same measurement."""
    wrapped = sense_cache.wrap(MostFrequentSense(), path=cache_file)
    assert wrapped.name == MostFrequentSense().name
