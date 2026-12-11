"""Atomic per-(model, split) output shards.

A shard accumulates one model/split's records, relation rows and pair rows in a
staging directory; `commit()` promotes it with a directory rename once all its
output is complete, so a shard is either entirely present or absent. Combined
outputs and the RUN_COMPLETE marker are written only when every planned shard
has committed; a rerun resumes from the committed shards.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Any

MANIFEST_NAME = "run_manifest.json"
STAGING_DIR = "_staging"
SHARD_DIR = "_shards"
COMPLETE_MARKER = "RUN_COMPLETE"


def _fallback(value: Any) -> Any:
    """Serialize numpy scalars as their JSON-native types, not as strings."""
    import numpy as np

    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def _atomic_write(path: str, payload: Any) -> None:
    """Write via a temporary file plus rename, so readers never see a partial."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


@dataclass
class Shard:
    """One model/seed's outputs, staged until that seed fully succeeds."""

    root: str
    model: str
    seed: int
    records: list[dict] = field(default_factory=list)
    relation_rows: list[dict] = field(default_factory=list)
    pair_rows: list[dict] = field(default_factory=list)
    committed: bool = False

    @property
    def key(self) -> str:
        return f"{self.model}__seed{self.seed}".replace("/", "_")

    @property
    def staging_path(self) -> str:
        return os.path.join(self.root, STAGING_DIR, self.key)

    @property
    def shard_path(self) -> str:
        return os.path.join(self.root, SHARD_DIR, self.key)

    # -- accumulation ------------------------------------------------------

    def add_record(self, payload: dict) -> None:
        self.records.append(payload)

    def add_relation_row(self, row: dict) -> None:
        self.relation_rows.append(row)

    def add_pair_rows(self, rows: list[dict]) -> None:
        self.pair_rows.extend(rows)

    # -- lifecycle ---------------------------------------------------------

    def begin(self) -> None:
        """Clear any staging left by a previous crashed attempt."""
        shutil.rmtree(self.staging_path, ignore_errors=True)
        os.makedirs(self.staging_path, exist_ok=True)

    def commit(self, validity: dict[str, Any]) -> str:
        """Promote staging to a shard. Call only after full success.

        `validity` is stored with the shard so the checks that authorised
        promotion travel with the data.
        """
        os.makedirs(self.staging_path, exist_ok=True)
        for name, rows in (
            ("relation_measurements.jsonl", self.relation_rows),
            ("pair_measurements.jsonl", self.pair_rows),
        ):
            with open(os.path.join(self.staging_path, name), "w", encoding="utf-8") as fh:
                for row in rows:
                    # `default=str` only for values JSON cannot represent
                    fh.write(json.dumps(row, sort_keys=True, default=_fallback) + "\n")
        for payload in self.records:
            _atomic_write(
                os.path.join(self.staging_path, "records", f"{payload['run_id']}.json"),
                payload,
            )
        _atomic_write(
            os.path.join(self.staging_path, "shard_meta.json"),
            {
                "model": self.model, "seed": self.seed,
                "n_records": len(self.records),
                "n_relation_rows": len(self.relation_rows),
                "n_pair_rows": len(self.pair_rows),
                "validity": validity,
                "committed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        os.makedirs(os.path.dirname(self.shard_path), exist_ok=True)
        shutil.rmtree(self.shard_path, ignore_errors=True)
        os.replace(self.staging_path, self.shard_path)   # atomic promotion
        self.committed = True
        return self.shard_path

    def abandon(self) -> None:
        """Discard a failed seed's staging. No partial shard is left behind."""
        shutil.rmtree(self.staging_path, ignore_errors=True)
        self.committed = False


@dataclass
class RunManifest:
    """Planned / completed / failed / pending model/seeds for one run."""

    root: str
    experiment: str
    planned: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    started_utc: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> str:
        return os.path.join(self.root, MANIFEST_NAME)

    @property
    def pending(self) -> list[str]:
        done = set(self.completed) | set(self.failed)
        return [k for k in self.planned if k not in done]

    @property
    def complete(self) -> bool:
        return bool(self.planned) and set(self.completed) == set(self.planned)

    def mark_completed(self, key: str) -> None:
        if key not in self.completed:
            self.completed.append(key)
        self.failed.pop(key, None)
        self.save()

    def mark_failed(self, key: str, reason: str) -> None:
        self.failed[key] = reason
        self.save()

    def save(self) -> None:
        _atomic_write(self.path, self.as_dict())

    def as_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "status": "complete" if self.complete else "INCOMPLETE",
            "planned": self.planned,
            "completed": sorted(self.completed),
            "failed": self.failed,
            "pending": self.pending,
            "n_planned": len(self.planned),
            "n_completed": len(self.completed),
            "n_failed": len(self.failed),
            "n_pending": len(self.pending),
            "started_utc": self.started_utc,
            "provenance": self.provenance,
        }

    @classmethod
    def load(cls, root: str, experiment: str) -> "RunManifest":
        path = os.path.join(root, MANIFEST_NAME)
        if not os.path.exists(path):
            return cls(root=root, experiment=experiment)
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            root=root, experiment=payload.get("experiment", experiment),
            planned=payload.get("planned", []),
            completed=payload.get("completed", []),
            failed=payload.get("failed", {}),
            started_utc=payload.get("started_utc", ""),
            provenance=payload.get("provenance", {}),
        )


def finalize(manifest: RunManifest) -> dict[str, Any]:
    """Combine shards into final outputs only if every planned shard completed."""
    root = manifest.root
    if not manifest.complete:
        manifest.save()
        return {
            "finalized": False,
            "reason": (
                f"run is INCOMPLETE: {len(manifest.completed)}/{len(manifest.planned)} "
                f"model/seeds completed, {len(manifest.failed)} failed, "
                f"{len(manifest.pending)} never attempted. No combined outputs "
                "written; this run is not publication evidence."
            ),
            **manifest.as_dict(),
        }

    records = relations = pairs = 0
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "per_relation_measurements.jsonl"), "w",
              encoding="utf-8") as rel_fh, \
         open(os.path.join(root, "per_pair_measurements.jsonl"), "w",
              encoding="utf-8") as pair_fh:
        for key in sorted(manifest.completed):
            shard = os.path.join(root, SHARD_DIR, key)
            for name, handle in (("relation_measurements.jsonl", rel_fh),
                                 ("pair_measurements.jsonl", pair_fh)):
                source = os.path.join(shard, name)
                if not os.path.exists(source):
                    continue
                with open(source, encoding="utf-8") as fh:
                    for line in fh:
                        handle.write(line)
                        if name.startswith("relation"):
                            relations += 1
                        else:
                            pairs += 1
            record_dir = os.path.join(shard, "records")
            if os.path.isdir(record_dir):
                for filename in sorted(os.listdir(record_dir)):
                    shutil.copyfile(
                        os.path.join(record_dir, filename),
                        os.path.join(root, filename),
                    )
                    records += 1

    summary = {
        "finalized": True, "n_records": records,
        "n_relation_rows": relations, "n_pair_rows": pairs,
        **manifest.as_dict(),
    }
    _atomic_write(os.path.join(root, COMPLETE_MARKER + ".json"), summary)
    manifest.save()
    return summary


def is_complete_run(root: str) -> bool:
    """True only for a run that finalized. Used by report generation."""
    return os.path.exists(os.path.join(root, COMPLETE_MARKER + ".json"))
