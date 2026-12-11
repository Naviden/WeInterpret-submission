"""The analysis plan read from a config: replication seeds, paired test,
confidence level, bootstrap resamples and multiple-comparison correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from src.statistics import inference


@dataclass(frozen=True)
class AnalysisPlan:
    """Replication counts and statistical settings for one experiment."""

    seeds: tuple[int, ...] = (0,)
    n_permutations: int = 1
    n_sign_flips: int = 1
    n_rotations: int = 1
    paired_test: str = "wilcoxon"
    alternative: str = "two-sided"
    confidence_level: float = 0.95
    bootstrap_resamples: int = 10_000
    correction: str = "holm"
    alpha: float = 0.05
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "AnalysisPlan":
        replication = dict(cfg.get("replication") or {})
        statistics = dict(cfg.get("statistics") or {})

        # `replication.seeds`, or a top-level `seeds`
        seeds = replication.get("seeds", cfg.get("seeds", [0]))
        plan = cls(
            seeds=tuple(int(s) for s in seeds),
            n_permutations=int(replication.get("n_permutations", 1)),
            n_sign_flips=int(replication.get("n_sign_flips", 1)),
            n_rotations=int(replication.get("n_rotations", 1)),
            paired_test=str(statistics.get("paired_test", "wilcoxon")),
            alternative=str(statistics.get("alternative", "two-sided")),
            confidence_level=float(statistics.get("confidence_level", 0.95)),
            bootstrap_resamples=int(statistics.get("bootstrap_resamples", 10_000)),
            correction=str(statistics.get("correction", "holm")),
            alpha=float(statistics.get("alpha", 0.05)),
        )
        plan.validate()
        return plan

    def validate(self) -> None:
        if not self.seeds:
            raise ValueError("replication.seeds must list at least one seed")
        if self.paired_test not in ("wilcoxon", "t"):
            raise ValueError(f"unknown paired_test {self.paired_test!r}")
        if self.correction not in ("holm", "fdr_bh", "bonferroni"):
            raise ValueError(f"unknown correction {self.correction!r}")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie in (0, 1)")
        for name in ("n_permutations", "n_sign_flips", "n_rotations"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    # -- application -------------------------------------------------------

    def summarize(self, values: Sequence[float], *, seed: int = 0) -> dict[str, float]:
        """mean / sd / n / CI at the configured level."""
        return inference.summarize(values, level=self.confidence_level, seed=seed)

    def interval(self, values: Sequence[float], *, seed: int = 0) -> inference.Interval:
        return inference.bootstrap_ci(
            values,
            level=self.confidence_level,
            n_resamples=self.bootstrap_resamples,
            seed=seed,
        )

    def compare(
        self, a: Sequence[float], b: Sequence[float], *, alternative: str | None = None
    ) -> dict[str, float]:
        """Paired test using the configured test and alternative."""
        return inference.paired_test(
            a, b, test=self.paired_test, alternative=alternative or self.alternative
        )

    def hierarchical_interval(self, by_seed: dict, *, seed: int = 0) -> inference.Interval:
        """Interval with seeds as the top-level replicate (relations nest within seeds)."""
        return inference.hierarchical_bootstrap(
            by_seed, level=self.confidence_level,
            n_resamples=self.bootstrap_resamples, seed=seed,
        )

    def correct(self, p_values: Sequence[float]) -> dict[str, Any]:
        """Multiple-comparison correction at the configured method and alpha."""
        return inference.correct(p_values, method=self.correction, alpha=self.alpha)

    # -- provenance --------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        """Recorded in every result so the analysis is reconstructible."""
        return {
            "seeds": list(self.seeds),
            "n_seeds": len(self.seeds),
            "n_permutations": self.n_permutations,
            "n_sign_flips": self.n_sign_flips,
            "n_rotations": self.n_rotations,
            "paired_test": self.paired_test,
            "alternative": self.alternative,
            "confidence_level": self.confidence_level,
            "bootstrap_resamples": self.bootstrap_resamples,
            "correction": self.correction,
            "alpha": self.alpha,
        }

