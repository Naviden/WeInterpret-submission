"""The result record written for each (method, model, split, setting): metrics plus the
metadata needed to reproduce them, and a content hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from src import config
from src.runs import provenance

# 2: added wordnet_path_policy, evidence_tier, dependency_versions, data_versions.
SCHEMA_VERSION = 2


def code_version() -> str:
    """Current git commit, with a dirty flag. Recorded on every run."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"], cwd=config.PROJECT_ROOT,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return f"{sha}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


@dataclass
class RunRecord:
    """A single (question, experiment, method, condition) measurement."""

    research_question: str
    experiment: str
    method: str
    embedding_model: str
    dataset: str
    split: str
    seed: int
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    transformation_or_intervention: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    runtime_seconds: float | None = None
    code_version: str = field(default_factory=code_version)
    schema_version: int = SCHEMA_VERSION

    # -- provenance --------------------------------------------------------
    # part of the run identity (see `identity()`)
    wordnet_path_policy: str = provenance.WORDNET_PATH_POLICY
    # derived from the run's characteristics when None; a supplied value is validated
    evidence_tier: str | None = None
    dependency_versions: dict[str, str] = field(
        default_factory=provenance.dependency_versions
    )
    data_versions: dict[str, Any] = field(default_factory=provenance.data_versions)
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    environment: dict[str, str] = field(
        default_factory=lambda: {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "host": "not-collected",
            "user": "not-collected",
        }
    )
    notes: str = ""

    # -- identity ----------------------------------------------------------

    def identity(self) -> dict[str, Any]:
        """The fields that identify the measurement; `run_id` hashes them.

        `evidence_tier` is reporting metadata and is excluded.
        """
        return {
            "research_question": self.research_question,
            "experiment": self.experiment,
            "method": self.method,
            "embedding_model": self.embedding_model,
            "dataset": self.dataset,
            "split": self.split,
            "seed": self.seed,
            "hyperparameters": self.hyperparameters,
            "transformation_or_intervention": self.transformation_or_intervention,
            "wordnet_path_policy": self.wordnet_path_policy,
        }

    def __post_init__(self) -> None:
        ceiling = provenance.derive_tier(
            embedding_model=self.embedding_model,
            dataset=self.dataset,
            transformation_or_intervention=self.transformation_or_intervention,
        )
        if self.evidence_tier is None:
            self.evidence_tier = ceiling
        else:
            provenance.check_tier_claim(str(self.evidence_tier), ceiling)

    @property
    def run_id(self) -> str:
        blob = json.dumps(self.identity(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, **asdict(self)}

    # -- persistence -------------------------------------------------------

    def path(self, root: str | None = None) -> str:
        """Destination for this record under the results root (the experiment name is
        appended unless the root already ends with it).
        """
        root = root or os.path.join(config.PROJECT_ROOT, "results")
        if os.path.basename(os.path.normpath(root)) == self.experiment:
            return os.path.join(root, f"{self.run_id}.json")
        return os.path.join(root, self.experiment, f"{self.run_id}.json")

    def save(self, root: str | None = None) -> str:
        target = self.path(root)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, indent=2, sort_keys=True, default=str)
        return target

    def save_into(self, directory: str) -> str:
        """Write straight into `directory`, appending nothing."""
        os.makedirs(directory, exist_ok=True)
        target = os.path.join(directory, f"{self.run_id}.json")
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, indent=2, sort_keys=True)
        return target

    @classmethod
    def load(cls, path: str) -> "RunRecord":
        """Read a record; a missing `wordnet_path_policy` is kept as missing."""
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        payload.pop("run_id", None)
        if payload.get("schema_version", 1) < 2:
            payload.setdefault("wordnet_path_policy", "legacy_nondeterministic")
            payload.setdefault("evidence_tier", provenance.SANITY_CHECK)
        return cls(**payload)


def load_all(experiment: str | None = None, root: str | None = None):
    """Every record on disk, as a DataFrame with metrics flattened to columns.

    This is the only input `reports/` is allowed to read.
    """
    import pandas as pd

    root = root or os.path.join(config.PROJECT_ROOT, "results")
    search = os.path.join(root, experiment) if experiment else root
    if not os.path.isdir(search):
        return pd.DataFrame()

    rows = []
    for dirpath, _, filenames in os.walk(search):
        for filename in sorted(filenames):
            if not filename.endswith(".json"):
                continue
            try:
                with open(os.path.join(dirpath, filename), encoding="utf-8") as fh:
                    payload = json.load(fh)
            except Exception:
                continue
            skip = ("metrics", "hyperparameters", "dependency_versions", "data_versions")
            flat = {k: v for k, v in payload.items() if k not in skip}
            flat.update({f"metric.{k}": v for k, v in (payload.get("metrics") or {}).items()})
            flat.update({f"hp.{k}": v for k, v in (payload.get("hyperparameters") or {}).items()})
            flat.update({f"dep.{k}": v for k, v in (payload.get("dependency_versions") or {}).items()})
            flat.update({f"data.{k}": v for k, v in (payload.get("data_versions") or {}).items()})
            # records without the field are marked explicitly
            flat.setdefault("wordnet_path_policy", "legacy_nondeterministic")
            flat.setdefault("evidence_tier", "unknown")
            rows.append(flat)
    return pd.DataFrame(rows)
