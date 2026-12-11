"""Variance ranking of relation rows.

The mapping pipeline keeps the 10,000 relations with the largest RSCA variance
before the delta cutoff; the relation-comparison core exposes the same step
as an option (off by default).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def row_variances(frame: pd.DataFrame, skip_columns: int = 2) -> pd.Series:
    """Per-row variance over the numeric columns after the identifier columns."""
    return frame[frame.columns[skip_columns:]].var(axis=1)


def filter_high_variance(
    frame: pd.DataFrame, threshold: float = 1.0, skip_columns: int = 2
) -> tuple[pd.DataFrame, pd.Series]:
    """Rows whose variance exceeds `threshold`, plus the full variance series."""
    variances = row_variances(frame, skip_columns)
    return frame[variances > threshold], variances


def variance_rank(
    frame: pd.DataFrame,
    top_n: int | None = None,
    percentile: float | None = None,
    skip_columns: int = 2,
    variances: pd.Series | None = None,
) -> pd.DataFrame:
    """Select and reorder rows by variance. From `create_max_variance_dataset`."""
    if variances is None:
        variances = row_variances(frame, skip_columns)
    if top_n is not None:
        return frame.loc[variances.nlargest(top_n).index]
    cutoff = np.percentile(variances, percentile if percentile is not None else 90)
    return frame[variances >= cutoff]
