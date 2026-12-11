"""Checks applied to a relation-comparison config before any computation.

Only `publication_evidence` configs are checked; each problem found stops the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.runs import provenance

MIN_SEEDS = 3


class PublicationReadinessError(RuntimeError):
    """Raised when a config does not meet the requirements below."""


@dataclass
class Readiness:
    experiment: str
    tier: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.problems

    def raise_if_not_ready(self) -> None:
        if self.ready:
            return
        bullets = "\n".join(f"  - {p}" for p in self.problems)
        raise PublicationReadinessError(f"{self.experiment}: configuration not ready:\n{bullets}")


def check_models(cfg: dict[str, Any], problems: list[str]) -> None:
    models = [str(m) for m in (cfg.get("embedding_models") or [])]
    if not models:
        problems.append("no embedding_models configured")
    synthetic = [m for m in models if provenance._is_synthetic_model(m)]
    if synthetic:
        problems.append(f"embedding model(s) {synthetic} are synthetic placeholders")
    corpus = cfg.get("corpus")
    if corpus and provenance._is_synthetic_dataset(corpus):
        problems.append(f"corpus {corpus!r} is a synthetic placeholder")


def check_design(cfg: dict[str, Any], plan, problems: list[str]) -> None:
    if len(plan.seeds) < MIN_SEEDS:
        problems.append(f"replication.seeds has {len(plan.seeds)} seed(s); at least {MIN_SEEDS} are required")
    if cfg.get("primary_metric") != "held_out_relation_auc":
        problems.append("primary_metric must be `held_out_relation_auc`")
    if cfg.get("discovery_fraction") is None:
        problems.append("no `discovery_fraction`: methods use discovery words, evaluation uses disjoint held-out pairs")
    if cfg.get("dims_per_relation") != 2:
        problems.append(f"dims_per_relation is {cfg.get('dims_per_relation')!r}; the primary setting is 2")
    if str(cfg.get("statistical_unit")) != "relation":
        problems.append("statistical_unit must be `relation`")
    if str(cfg.get("top_level_replicate")) != "seed":
        problems.append("top_level_replicate must be `seed`")
    if not cfg.get("primary_methods"):
        problems.append("no `primary_methods` declared")
    if int(cfg.get("min_pairs_per_class", 0)) < 10:
        problems.append("min_pairs_per_class must be >= 10")
    if float(cfg.get("max_abs_pair_smd", 1.0)) > 0.10:
        problems.append("max_abs_pair_smd must be <= 0.10")
    if int(cfg.get("min_eligible_relations", 0)) < 10:
        problems.append("min_eligible_relations must be >= 10")
    corpus = str(cfg.get("corpus", "")).lower()
    if corpus and corpus != "synthetic" and not cfg.get("corpus_content_sha256"):
        problems.append("no `corpus_content_sha256` for the external corpus")
    if plan.bootstrap_resamples < 1000:
        problems.append(f"statistics.bootstrap_resamples is {plan.bootstrap_resamples}; use >= 1000")


def check_stability_design(cfg: dict[str, Any], problems: list[str]) -> None:
    """Mapping stability (appendix, extension beyond nouns)."""
    if cfg.get("statistical_unit") != "replicate_pair":
        problems.append(
            "statistical_unit must be `replicate_pair`; counting every "
            "pairwise comparison among runs treats dependent comparisons as "
            "independent replicates"
        )
    if cfg.get("top_level_replicate") != "replicate_pair":
        problems.append("top_level_replicate must be `replicate_pair`")
    if int(cfg.get("n_replicates", 0)) < 10:
        problems.append(
            f"n_replicates is {cfg.get('n_replicates', 0)}; fewer than 10 "
            "independent replicate pairs cannot support an interval"
        )
    configured = list(cfg.get("primary_methods", ()))
    for control in ("frequency_only", "mean_difference", "matched_random"):
        if control not in configured:
            problems.append(
                f"missing the `{control}` control; a stability number with no "
                "baseline cannot be read as good or bad"
            )
    if int(cfg.get("dims_per_relation", 0)) <= 0:
        problems.append("dims_per_relation must be a positive integer")
    if cfg.get("primary_metric") != "chance_corrected_topk_agreement":
        problems.append(
            "primary_metric must be chance-corrected; raw top-k Jaccard has "
            "a near-zero chance baseline in a high-dimensional space and "
            "would be read as poor agreement when it is far above chance"
        )
    if int(cfg.get("min_shared_relations", 0)) < 10:
        problems.append(
            "min_shared_relations must be >= 10; a replicate with fewer "
            "shared relations cannot support an agreement estimate"
        )
    vocabulary = cfg.get("vocabulary", {})
    if "seed" in vocabulary:
        problems.append(
            "vocabulary.seed is fixed, which would make every replicate draw "
            "the same words; replicates are seeded from replicate_seed_base"
        )


def check(cfg: dict[str, Any], experiment: str, plan) -> Readiness:
    tier = provenance.config_tier(cfg)
    result = Readiness(experiment=experiment, tier=tier)
    if tier != provenance.PUBLICATION_EVIDENCE:
        result.notes.append(f"tier is {tier!r}; checks not applied")
        return result
    check_models(cfg, result.problems)
    if experiment == "mapping_stability":
        check_stability_design(cfg, result.problems)
    else:
        check_design(cfg, plan, result.problems)
    return result


def require_ready(cfg: dict[str, Any], experiment: str, plan) -> Readiness:
    result = check(cfg, experiment, plan)
    result.raise_if_not_ready()
    return result
