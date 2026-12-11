"""Regression checks for the numbering of the eleven tables in the journal paper."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_tables(*selection):
    p = subprocess.run(
        [sys.executable, "-B", str(ROOT / "reproduce.py"), *selection, "--json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
        env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    )
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def all_tables():
    return read_tables("--all")


def test_current_numbers_and_row_counts(all_tables):
    assert list(all_tables) == [str(i) for i in range(1,12)] + ["human"]
    assert {k: len(v) for k,v in all_tables.items()} == dict(zip(
        list(all_tables), [8,6,2,4,31,6,40,42,8,31,4,1]))


def test_geometry_is_table_four_and_keeps_percent_separate_from_jaccard(all_tables):
    rows = read_tables("--table", "4")["4"]
    assert rows == all_tables["4"]
    assert [(r["space"],round(r["retention10_pct"],1),round(r["jaccard10"],3))
            for r in rows] == [("spine",69.5,.552),("polar",36.8,.245),
                              ("spine",71.3,.573),("polar",32.8,.213)]


def test_coordinate_first_results_and_interval_families(all_tables):
    def printed(rows):
        return [
            (r["annotation"],r["confidence"],r["evaluable_coordinates"],
             r["evaluable_coordinate_frames"],round(r["difference"],4),
             tuple(round(v,4) for v in r["interval"]))
            for r in rows
        ]
    assert printed(all_tables["3"]) == [
        ("released_rsca",.975,33,85,.0087,(-.0554,.0768)),
        ("released_rsca",.975,32,81,.0053,(-.0729,.0969))]
    assert printed(all_tables["11"]) == [
        ("rebuilt_rsca",.95,38,84,.0187,(-.0394,.0825)),
        ("raw",.95,128,1029,-.0013,(-.0150,.0071)),
        ("rebuilt_rsca",.95,29,64,.0141,(-.0410,.0886)),
        ("raw",.95,128,1116,.0013,(-.0049,.0073))]


def test_classification_short_and_full_share_the_same_estimates(all_tables):
    report=all_tables["5"]
    full=all_tables["10"]
    assert [set(r)-set(s) for r,s in zip(full,report)] == [
        {"acc_ci95","f1_ci95","p","p_holm"}] * len(report)
    assert [{k:r[k] for k in s} for r,s in zip(full,report)] == report


def test_ablation_includes_corrected_multiqa_coverage_in_table_seven(all_tables):
    row, = (r for r in all_tables["7"] if r["model"]=="multi-qa-mpnet-base-dot-v1" and r["step"]==0)
    assert round(row["coverage_pct"],1) == 98.0
