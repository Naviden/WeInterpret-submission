"""Confidence intervals, paired tests and multiple-comparison correction."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    level: float
    method: str
    n: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap_ci(
    values: Sequence[float],
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    statistic=np.mean,
) -> Interval:
    """Percentile bootstrap interval. Distribution-free, which matters here
    because coherence and overlap scores are bounded and skewed."""
    data = np.asarray(list(values), dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        return Interval(np.nan, np.nan, np.nan, level, "bootstrap", 0)
    if data.size == 1:
        v = float(statistic(data))
        return Interval(v, v, v, level, "bootstrap", 1)

    rng = np.random.default_rng(seed)
    draws = rng.choice(data, size=(n_resamples, data.size), replace=True)
    stats = statistic(draws, axis=1)
    alpha = (1 - level) / 2
    return Interval(
        point=float(statistic(data)),
        low=float(np.quantile(stats, alpha)),
        high=float(np.quantile(stats, 1 - alpha)),
        level=level,
        method="bootstrap",
        n=int(data.size),
    )


def paired_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    test: str = "wilcoxon",
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Paired comparison of two methods on the same units (Wilcoxon signed-rank by
    default), with an effect size.
    """
    from scipy import stats as sp

    x, y = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"paired test needs equal lengths, got {x.shape} and {y.shape}")
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if x.size < 2:
        return {"statistic": np.nan, "p_value": np.nan, "n": int(x.size),
                "effect_size": np.nan, "mean_difference": np.nan}

    diff = x - y
    if test == "wilcoxon":
        if np.allclose(diff, 0):
            statistic, p = 0.0, 1.0
        else:
            statistic, p = sp.wilcoxon(x, y, alternative=alternative)
    elif test == "t":
        statistic, p = sp.ttest_rel(x, y, alternative=alternative)
    else:
        raise ValueError(f"unknown test {test!r}; expected 'wilcoxon' or 't'")

    sd = diff.std(ddof=1)
    return {
        "statistic": float(statistic),
        "p_value": float(p),
        "n": int(x.size),
        "mean_difference": float(diff.mean()),
        "effect_size": float(diff.mean() / sd) if sd > 0 else 0.0,  # Cohen's dz
        "test": test,
    }


def correct(p_values: Sequence[float], method: str = "holm", alpha: float = 0.05):
    """Multiple-comparison correction (holm, fdr_bh or bonferroni)."""
    p = np.asarray(list(p_values), dtype=float)
    n = p.size
    if n == 0:
        return {"adjusted": [], "rejected": [], "method": method, "alpha": alpha}

    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)

    if method == "bonferroni":
        adjusted = np.minimum(p * n, 1.0)
    elif method == "holm":
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (n - rank) * p[idx])
            adjusted[idx] = min(running, 1.0)
    elif method == "fdr_bh":
        running = 1.0
        for rank in range(n - 1, -1, -1):
            idx = order[rank]
            running = min(running, p[idx] * n / (rank + 1))
            adjusted[idx] = min(running, 1.0)
    else:
        raise ValueError(f"unknown correction {method!r}")

    return {
        "adjusted": adjusted.tolist(),
        "rejected": (adjusted < alpha).tolist(),
        "method": method,
        "alpha": alpha,
        "n_tests": int(n),
    }


def summarize(values: Sequence[float], *, level: float = 0.95, seed: int = 0) -> dict[str, float]:
    """mean / sd / n / CI - the standard cell of every generated table."""
    data = np.asarray(list(values), dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        return {"mean": np.nan, "std": np.nan, "n": 0, "ci_low": np.nan, "ci_high": np.nan}
    ci = bootstrap_ci(data, level=level, seed=seed)
    return {
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "n": int(data.size),
        "ci_low": ci.low,
        "ci_high": ci.high,
    }


def hierarchical_bootstrap(
    by_seed: dict,
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Interval:
    """Percentile interval respecting the seed -> relation nesting.

    Each resample draws seeds with replacement, then relations with replacement
    within each drawn seed, and takes the mean of the per-seed means.
    `by_seed` maps seed -> sequence of relation-level effects.
    """
    seeds = [k for k, v in by_seed.items() if len(v) > 0]
    if not seeds:
        return Interval(np.nan, np.nan, np.nan, level, "hierarchical_bootstrap", 0)

    arrays = {k: np.asarray(by_seed[k], dtype=float) for k in seeds}
    point = float(np.mean([arrays[k].mean() for k in seeds]))
    if len(seeds) == 1 and arrays[seeds[0]].size == 1:
        return Interval(point, point, point, level, "hierarchical_bootstrap", 1)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        chosen = rng.choice(len(seeds), size=len(seeds), replace=True)
        means = []
        for j in chosen:
            values = arrays[seeds[j]]
            picks = rng.integers(0, values.size, size=values.size)
            means.append(values[picks].mean())
        draws[i] = float(np.mean(means))

    alpha = (1 - level) / 2
    return Interval(
        point=point,
        low=float(np.quantile(draws, alpha)),
        high=float(np.quantile(draws, 1 - alpha)),
        level=level,
        method="hierarchical_bootstrap",
        n=len(seeds),
    )
