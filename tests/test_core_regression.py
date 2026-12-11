"""The relation-comparison core (src/weinterpret) reproduces the mapping pipeline.

`reference_pipeline` below is the counting, thresholding and RSCA logic of the
mapping pipeline (scripts/build_mapping.py), with file I/O and model loading
removed. Both implementations are driven with the same synthetic embeddings and
sense paths, so no model or WordNet download is needed.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from src.embeddings.base import ArrayModel
from src.weinterpret import core


# --------------------------------------------------------------------------
# Reference implementation.
# --------------------------------------------------------------------------


def _get_top_n_perc(data, n):
    threshold = np.percentile(data, 100 - n)
    return [i + 1 for i in np.where(data >= threshold)[0]]


def _elementwise_abs_diff(vec1, vec2):
    return np.abs(np.array(vec1) - np.array(vec2))


def _overlapping_pairs(lst):
    return [lst[i : i + 2] for i in range(len(lst) - 1)]


def _filter_rows(df, min_count):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return df[df[numeric_cols].max(axis=1) > min_count]


def _filter_high_variance_rows(df, threshold=1):
    numeric_columns = df.columns[2:]
    row_variances = df[numeric_columns].var(axis=1)
    return df[row_variances > threshold], row_variances


def _create_max_variance_dataset(df, variances, top_n=None):
    return df.loc[variances.nlargest(top_n).index]


def _find_top_levels_by_column(df, threshold=0.05):
    result_dict = {}
    for col in df.columns[2:]:
        max_value = df[col].max()
        top_indices = df[df[col] >= (max_value - threshold)].index
        for idx in top_indices:
            level_0, level_1 = df.loc[idx, "level_0"], df.loc[idx, "level_1"]
            key = (level_0, level_1)
            if key not in result_dict:
                result_dict[key] = {"level_0": level_0, "level_1": level_1, "flagged_columns": []}
            result_dict[key]["flagged_columns"].append(col)

    result_df = pd.DataFrame(
        [
            {
                "level_0": i["level_0"],
                "level_1": i["level_1"],
                "flagged_columns": ", ".join(map(str, i["flagged_columns"])),
            }
            for i in result_dict.values()
        ]
    )
    if result_df.empty:
        return pd.DataFrame(columns=["level_0", "level_1", "flagged_columns"])
    result_df["num_columns"] = result_df["flagged_columns"].apply(lambda x: len(x.split(", ")))
    return result_df.sort_values("num_columns", ascending=False).drop("num_columns", axis=1)


def reference_pipeline(pair_paths, vectors, *, top_percent=5, min_count=100,
                         variance_threshold=0.5, top_n=10_000, threshold=0.05):
    """Reference implementation of the mapping pipeline, apart from I/O."""
    pair_path_df = pd.DataFrame(pair_paths, columns=["w1", "w2", "path"])
    pair_path_df["v1"] = [vectors[w] for w in pair_path_df["w1"]]
    pair_path_df["v2"] = [vectors[w] for w in pair_path_df["w2"]]
    pair_path_df["distance"] = [
        _elementwise_abs_diff(j, k) for j, k in zip(pair_path_df["v1"], pair_path_df["v2"])
    ]
    pair_path_df["top_5"] = [_get_top_n_perc(dd, top_percent) for dd in pair_path_df["distance"]]
    pair_path_df["pairs"] = [_overlapping_pairs(p) for p in pair_path_df["path"]]

    pair_counts = defaultdict(lambda: defaultdict(int))
    for _, row in pair_path_df.iterrows():
        for index in row["top_5"]:
            for pair in row["pairs"]:
                pair_counts[tuple(sorted(pair))][index] += 1

    df_output = pd.DataFrame(pair_counts).fillna(0).astype(int).T
    df_output = df_output.reindex(sorted(df_output.columns), axis=1)
    df_output.reset_index(inplace=True)
    df_output_temp = _filter_rows(df_output, min_count)

    sf = df_output_temp.drop(columns=["level_0", "level_1"])
    sf = sf.div(sf.max(axis=1), axis=0)
    sf = sf[~(sf.sum(axis=1) == 0)]

    rca_num = sf.div(sf.sum(axis=1), axis=0)
    rca_den = sf.sum(axis=0) / sf.sum().sum()
    rca = rca_num / rca_den
    rsca = (rca - 1) / (rca + 1)

    rsca["level_0"] = df_output_temp["level_0"]
    rsca["level_1"] = df_output_temp["level_1"]
    for col in ("level_1", "level_0"):
        moved = rsca.pop(col)
        rsca.insert(0, col, moved)

    _, variances = _filter_high_variance_rows(rsca, threshold=variance_threshold)
    normalized_df = _create_max_variance_dataset(rsca, variances, top_n=top_n)
    return _find_top_levels_by_column(normalized_df, threshold=threshold)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


class FixedSenses:
    """A SenseStrategy backed by a lookup table - no WordNet needed."""

    name = "fixed"

    def __init__(self, paths):
        self._paths = paths

    def path(self, word1, word2):
        return self._paths.get((word1, word2))


@pytest.fixture
def scenario():
    """Synthetic vocabulary, embeddings and sense paths.

    Sized deliberately: 60 words give 1770 pairs over a 6-concept hierarchy, so
    per-cell counts span roughly 1..250. That range is what lets the min_count
    filter actually cut in the parametrized test - with a smaller vocabulary
    every count sits below the threshold and the comparison is vacuous.
    """
    rng = np.random.default_rng(20260812)
    n_dims = 64
    words = [f"w{i:02d}" for i in range(60)]
    vectors = {w: rng.normal(size=n_dims) for w in words}

    concepts = ["entity", "animal", "mammal", "vehicle", "plant", "artifact"]
    paths, pair_list = {}, []
    for i, a in enumerate(words):
        for b in words[i + 1 :]:
            length = 3 + ((i + len(b)) % 3)
            start = (i + len(b)) % (len(concepts) - length)
            paths[(a, b)] = [a] + concepts[start : start + length] + [b]
            pair_list.append((a, b))
    return words, vectors, paths, pair_list, n_dims


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_core_matches_reference(scenario):
    """The whole pipeline, end to end, must be byte-identical."""
    words, vectors, paths, pair_list, n_dims = scenario
    min_count = 20

    expected = reference_pipeline(
        [(a, b, paths[(a, b)]) for a, b in pair_list], vectors, min_count=min_count
    )

    result = core.run(
        words,
        ArrayModel(vectors, name="synthetic"),
        FixedSenses(paths),
        core.WeInterpretConfig(min_count=min_count, apply_variance_filter=True),
        pairs=pair_list,
    )

    pd.testing.assert_frame_equal(
        result.peculiar.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("min_count", [0, 5, 20, 50])
def test_matches_across_min_count(scenario, min_count):
    """Agreement must hold wherever the min-count filter cuts."""
    words, vectors, paths, pair_list, _ = scenario
    expected = reference_pipeline(
        [(a, b, paths[(a, b)]) for a, b in pair_list], vectors, min_count=min_count
    )
    result = core.run(
        words, ArrayModel(vectors), FixedSenses(paths),
        core.WeInterpretConfig(min_count=min_count, apply_variance_filter=True),
        pairs=pair_list,
    )
    pd.testing.assert_frame_equal(
        result.peculiar.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )


def test_stage_helpers_match_reference(scenario):
    """Each stage function, against the reference."""
    _, vectors, paths, pair_list, _ = scenario
    a, b = pair_list[0]

    diff_new = core.dimension_differences(vectors[a][None, :], vectors[b][None, :])[0]
    np.testing.assert_array_equal(diff_new, _elementwise_abs_diff(vectors[a], vectors[b]))

    assert core.top_percent_dims(diff_new, 5) == _get_top_n_perc(diff_new, 5)
    assert core.overlapping_pairs(paths[(a, b)]) == _overlapping_pairs(paths[(a, b)])


def test_dropped_pairs_are_reported(scenario):
    """Pairs without a WordNet path are counted in `stats`."""
    words, vectors, paths, pair_list, _ = scenario
    partial = {k: v for i, (k, v) in enumerate(paths.items()) if i % 3}

    result = core.run(
        words, ArrayModel(vectors), FixedSenses(partial),
        core.WeInterpretConfig(min_count=0), pairs=pair_list,
    )
    dropped = result.stats["n_pairs_dropped_no_path"]
    assert dropped == len(pair_list) - len(partial)
    assert result.stats["n_pairs_with_path"] == len(partial)
    assert 0.0 < result.stats["path_success_rate"] < 1.0


def test_mapping_inverts_the_peculiar_table(scenario):
    """Every flagged column becomes a labelled dimension, 0-indexed."""
    words, vectors, paths, pair_list, n_dims = scenario
    result = core.run(
        words, ArrayModel(vectors), FixedSenses(paths),
        core.WeInterpretConfig(min_count=0), pairs=pair_list,
    )
    mapping = result.mapping
    assert mapping.n_dims == n_dims
    assert all(0 <= d < n_dims for d in mapping.labels)

    flagged = {
        int(tok)
        for _, row in result.peculiar.iterrows()
        for tok in str(row["flagged_columns"]).split(", ")
        if tok.strip().isdigit()
    }
    # peculiar columns are 1-indexed; the mapping contract is 0-indexed
    assert {d + 1 for d in mapping.labels} == flagged
