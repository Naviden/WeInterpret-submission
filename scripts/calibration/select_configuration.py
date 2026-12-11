"""Calibration (Section 4): rank the (rho, tau, delta) grid points.

Reads results/calibration/grid_stsb.csv, keeps dampen values of 0.5, 0.8 and
1.0, and ranks grid points by the median change in Pearson correlation over
models and (boost, dampen) settings, reporting ties.

    python scripts/calibration/select_configuration.py
"""

from __future__ import annotations

import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    df = pd.read_csv(os.path.join(ROOT, "results", "calibration", "grid_stsb.csv"))
    df["config"] = df["peculiar_df_path"].map(lambda p: re.search(r"_V63_(.+)\.csv$", p).group(1))
    df = df[df["dampen"] > 0.2]
    stats = (df.groupby("config")["diff_pearson_sem"].agg(["median", "mean", "count"])
             .sort_values(["median", "mean"], ascending=False))
    models = df.groupby("config")["model_name"].nunique()
    stats["models"] = models
    print("grid points ranked by median change in Pearson (dampen in {0.5, 0.8, 1.0}):")
    print(stats.head(10).to_string(float_format=lambda v: f"{v:.3e}"))
    best = stats["median"].max()
    tied = stats.index[stats["median"] == best].tolist()
    print(f"\nhighest median: {best:.6e}, reached by {len(tied)} grid point(s): {', '.join(tied)}")
    incomplete = models[models < models.max()]
    if len(incomplete):
        print(f"grid points not evaluated on every model: {len(incomplete)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
