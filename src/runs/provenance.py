"""Provenance stamped onto every result record: the WordNet path policy, the
versions of libraries and data that can change a number, and the evidence tier.
"""

from __future__ import annotations

import importlib
from typing import Any

# Identifies the sense-path construction: synset candidates are ordered by name
# before selection, so paths do not depend on PYTHONHASHSEED.
WORDNET_PATH_POLICY = "deterministic_v1"

# Libraries whose version can change a reported number.
_TRACKED = ("numpy", "pandas", "scipy", "sklearn", "nltk", "sentence_transformers", "torch")


def _version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def dependency_versions() -> dict[str, str]:
    """Installed versions of the libraries that can move a result.

    Absent libraries are omitted rather than recorded as "missing", so a record
    states what was actually used.
    """
    found = {name: _version(name) for name in _TRACKED}
    return {name: v for name, v in found.items() if v is not None}


def wordnet_version() -> str | None:
    """The WordNet database revision, which is not the same as the NLTK version."""
    try:
        from nltk.corpus import wordnet

        return str(wordnet.get_version())
    except Exception:
        return None


def data_versions(**extra: Any) -> dict[str, Any]:
    """Versions of the data a run consumed (WordNet, plus any `extra` entries)."""
    out: dict[str, Any] = {}
    version = wordnet_version()
    if version is not None:
        out["wordnet"] = version
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


# -- evidence tiers ---------------------------------------------------------
#
# What a record may be used for: sanity checks and runs on synthetic embeddings
# are never evidence about real embeddings.

SANITY_CHECK = "sanity_check"
SYNTHETIC_VALIDATION = "synthetic_validation"
PUBLICATION_EVIDENCE = "publication_evidence"

EVIDENCE_TIERS = (SANITY_CHECK, SYNTHETIC_VALIDATION, PUBLICATION_EVIDENCE)

TIER_DESCRIPTIONS = {
    SANITY_CHECK: (
        "A property the pipeline must satisfy by construction (e.g. permutation "
        "invariance reading 1.000). A failure is a bug, not a finding; a pass is "
        "not evidence about embeddings."
    ),
    SYNTHETIC_VALIDATION: (
        "Run on synthetic or randomised inputs to confirm the machinery detects "
        "an effect when one exists and reports none when it does not. Numbers "
        "must never appear in a paper as findings."
    ),
    PUBLICATION_EVIDENCE: (
        "Run on real embeddings and real data under the pre-registered "
        "configuration. Only these records support claims."
    ),
}


# Ordered by how much a record is allowed to claim.
TIER_RANK = {SANITY_CHECK: 0, SYNTHETIC_VALIDATION: 1, PUBLICATION_EVIDENCE: 2}

# Model names that do not denote a real embedding model.
SYNTHETIC_MODEL_NAMES = frozenset({"synthetic", "random", "dummy", "fake", "array"})

# Conditions that are invariance self-tests rather than measurements.
SANITY_TRANSFORMATIONS = ("permutation", "sign-flip", "signflip", "identity")


def validate_tier(tier: str) -> str:
    if tier not in EVIDENCE_TIERS:
        raise ValueError(
            f"unknown evidence tier {tier!r}; expected one of {list(EVIDENCE_TIERS)}"
        )
    return tier


def _is_synthetic_model(name: Any) -> bool:
    text = str(name).strip().lower()
    return text in SYNTHETIC_MODEL_NAMES or text.startswith("synthetic")


def _is_synthetic_dataset(name: Any) -> bool:
    text = str(name).strip().lower()
    return "synthetic" in text or text.endswith(("-smoke", "_smoke"))


def _is_sanity_condition(label: Any) -> bool:
    if label is None:
        return False
    text = str(label).strip().lower()
    return text.startswith(SANITY_TRANSFORMATIONS)


def derive_tier(
    *,
    embedding_model: Any,
    dataset: Any = None,
    transformation_or_intervention: Any = None,
) -> str:
    """The highest evidence tier a run's characteristics support (synthetic models
    or datasets are never publication evidence).
    """
    if _is_sanity_condition(transformation_or_intervention):
        return SANITY_CHECK
    if _is_synthetic_model(embedding_model) or _is_synthetic_dataset(dataset):
        return SYNTHETIC_VALIDATION
    return PUBLICATION_EVIDENCE


def check_tier_claim(declared: str, ceiling: str) -> str:
    """Reject a declared tier that claims more than the run can support."""
    validate_tier(declared)
    validate_tier(ceiling)
    if TIER_RANK[declared] > TIER_RANK[ceiling]:
        raise ValueError(
            f"evidence_tier {declared!r} exceeds what this run supports "
            f"({ceiling!r}). Tier follows the run's characteristics - synthetic "
            "models and invariance conditions cannot be relabelled into evidence."
        )
    return declared


def config_tier(cfg: dict[str, Any]) -> str:
    """The tier a config can support: its declared tier, capped by its characteristics."""
    models = cfg.get("embedding_models") or []
    dataset = cfg.get("dataset") or cfg.get("task")
    ceiling = PUBLICATION_EVIDENCE
    if models and all(_is_synthetic_model(m) for m in models):
        ceiling = SYNTHETIC_VALIDATION
    elif _is_synthetic_dataset(dataset):
        ceiling = SYNTHETIC_VALIDATION

    declared = cfg.get("evidence_tier")
    if not declared:
        return ceiling
    return check_tier_claim(str(declared), ceiling)



infer_tier = config_tier
