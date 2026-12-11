"""Experiment 4 analysis: mapping stability across independent vocabulary samples.

Reads frozen records only. Three outcomes are kept apart, because they answer
different questions and only one of them is about WeInterpret:

1. **Relation-availability retention** - a property of the sampling and
   extraction pipeline. All four methods share one eligible relation universe by
   design, so this number is identical across them and is NOT evidence that
   WeInterpret is stable.
2. **Chance-corrected top-k dimension agreement** - the comparative outcome.
3. **Evidence overlap** - agreement split by whether the two samples shared any
   supporting word pairs, separating resampling consistency from out-of-sample
   stability. Descriptive and secondary.

The `matched_random` cells are not a two-sample control and are excluded by
name; the chance correction is analytic (mapping_reproducibility.expected_jaccard),
and side-aware matched-random records are read when present.
"""

from __future__ import annotations

import glob
import json
import os

# Not a two-sample control; excluded from stability tables.
INVALID_METHODS = ("matched_random",)
REPORTABLE_METHODS = ("weinterpret_rsca", "frequency_only", "mean_difference")
ADDENDUM_METHOD = "matched_random_side_aware_v2"


def load_records(root: str) -> list[dict]:
    """Promoted result records only, including side-aware matched-random records.

    Run markers, shard metadata and provenance files describe the run rather than
    measuring anything, so they are excluded by name.
    """
    skip = ("RUN_COMPLETE", "run_manifest", "shard_meta", "ADDENDUM_PROVENANCE")
    scratch = ("_staging", "_shards")
    out = []
    for path in sorted(glob.glob(f"{root}/**/*.json", recursive=True)):
        if any(t in os.path.basename(path) for t in skip):
            continue
        if any(part in scratch for part in path.split(os.sep)):
            continue
        out.append(json.load(open(path, encoding="utf-8")))
    return out


def reportable(records: list[dict]) -> list[dict]:
    """Records admissible in a report: the invalid control is dropped."""
    return [r for r in records if r["method"] not in INVALID_METHODS]
