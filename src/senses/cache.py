"""Persistent SQLite cache of WordNet paths, keyed by (word1, word2, sense strategy).

The whole table is read into memory on open; new paths are written in batches.
A cached and an uncached run produce identical results.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

from src import config

FLUSH_EVERY = 20_000


class CachedSenseStrategy:
    """Wraps a sense strategy with the persistent path cache; `name` reports the
    wrapped strategy's name, so cached and uncached runs share a run identity.
    """

    def __init__(self, strategy, path: str | None = None, flush_every: int = FLUSH_EVERY):
        self.strategy = strategy
        self.name = strategy.name
        self.flush_every = flush_every
        # not named `path`, which is the strategy's method
        self.cache_path = path or os.path.join(
            config.CACHE_PATH, f"wordnet_paths_{strategy.name}.sqlite"
        )
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)

        self._memory: dict[tuple[str, str], list[str] | None] = {}
        self._pending: list[tuple[str, str, str | None]] = []
        self.hits = 0
        self.misses = 0
        self._connect()
        self._load()

    # -- storage -----------------------------------------------------------

    def _connect(self) -> None:
        self._db = sqlite3.connect(self.cache_path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS paths ("
            "  w1 TEXT NOT NULL, w2 TEXT NOT NULL, path TEXT,"
            "  PRIMARY KEY (w1, w2))"
        )
        self._db.commit()

    def _load(self) -> None:
        for w1, w2, blob in self._db.execute("SELECT w1, w2, path FROM paths"):
            self._memory[(w1, w2)] = None if blob is None else blob.split("\t")

    def flush(self) -> None:
        if not self._pending:
            return
        self._db.executemany(
            "INSERT OR REPLACE INTO paths (w1, w2, path) VALUES (?, ?, ?)", self._pending
        )
        self._db.commit()
        self._pending.clear()

    def close(self) -> None:
        self.flush()
        self._db.close()

    # -- SenseStrategy -----------------------------------------------------

    def path_key(self, word1: str, word2: str) -> tuple[str, str]:
        """Order-independent key. `path(a,b)` and `path(b,a)` are not the same
        chain, so the key keeps the original order rather than sorting."""
        return (word1, word2)

    def path(self, word1: str, word2: str) -> list[str] | None:
        key = self.path_key(word1, word2)
        if key in self._memory:
            self.hits += 1
            return self._memory[key]

        self.misses += 1
        result = self.strategy.path(word1, word2)
        self._memory[key] = result
        self._pending.append((word1, word2, None if result is None else "\t".join(result)))
        if len(self._pending) >= self.flush_every:
            self.flush()
        return result

    # -- reporting ---------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "cache_entries": len(self._memory),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "cache_hit_rate": self.hits / total if total else 0.0,
        }

    def __enter__(self) -> "CachedSenseStrategy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"CachedSenseStrategy({self.strategy.name!r}, "
            f"entries={len(self._memory)}, path={self.cache_path!r})"
        )


def wrap(strategy, enabled: bool = True, path: str | None = None):
    """Wrap a strategy when caching is enabled, otherwise return it unchanged."""
    return CachedSenseStrategy(strategy, path=path) if enabled else strategy
