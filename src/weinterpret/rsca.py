"""RCA / RSCA normalisation of the relation x dimension frequency matrix.

Each relation's counts are first divided by their maximum; then

    rca[i, j]  = (f[i, j] / sum_j f[i, j]) / (sum_i f[i, j] / sum_ij f[i, j])
    rsca[i, j] = (rca[i, j] - 1) / (rca[i, j] + 1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def row_normalize(matrix: pd.DataFrame) -> pd.DataFrame:
    """Divide each row by its maximum, then drop all-zero rows."""
    normalized = matrix.div(matrix.max(axis=1), axis=0)
    return normalized[~(normalized.sum(axis=1) == 0)]


def rca(matrix: pd.DataFrame) -> pd.DataFrame:
    """Revealed comparative advantage of each (row, column) cell."""
    numerator = matrix.div(matrix.sum(axis=1), axis=0)
    denominator = matrix.sum(axis=0) / matrix.sum().sum()
    return numerator / denominator


def rsca(matrix: pd.DataFrame) -> pd.DataFrame:
    """RCA squashed symmetrically onto (-1, 1)."""
    r = rca(matrix)
    return (r - 1) / (r + 1)


def normalize(
    frequency_matrix: pd.DataFrame,
    *,
    method: str = "rsca",
) -> pd.DataFrame:
    """Normalise a numeric relation x dimension matrix ('rsca' by default; 'rca',
    'max', 'zscore' and 'none' are also available).
    """
    if method == "none":
        return frequency_matrix

    if method == "zscore":
        std = frequency_matrix.std(axis=0).replace(0, np.nan)
        return (frequency_matrix - frequency_matrix.mean(axis=0)) / std

    scaled = row_normalize(frequency_matrix)
    if method == "max":
        return scaled
    if method == "rca":
        return rca(scaled)
    if method == "rsca":
        return rsca(scaled)
    raise ValueError(
        f"unknown normalization method {method!r}; "
        "expected one of: rsca, rca, max, zscore, none"
    )


AVAILABLE = ("rsca", "rca", "max", "zscore", "none")
