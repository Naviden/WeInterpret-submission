"""Table 6: STS-B changes from the per-model results, with Holm's correction over
the six null p-values for Spearman.

    python -m experiments.semantic_similarity.make_table
"""

from __future__ import annotations

import argparse
import json
import os

from experiments.classification.make_table import holm
from experiments.semantic_similarity import run as sts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=sts.CONFIG)
    parser.add_argument("--results", default=sts.OUT_DIR)
    args = parser.parse_args(argv)
    cfg = sts.load_config(args.config)
    results = {m: json.load(open(os.path.join(args.results, f"{m.replace('/', '--')}.json"), encoding="utf-8"))
               for m in cfg["models"]}
    adjusted = holm({m: r["random_dimension_null"]["p_value_spearman"] for m, r in results.items()})
    print(f"{'model':28s} {'untuned Sp.':>11s} {'dSpearman [95% CI]':>32s} {'dPearson [95% CI]':>32s} {'p':>6s} {'p_Holm':>6s}")
    for m, r in results.items():
        t = r["tuned"]
        print(f"{m:28s} {t['original']['spearman']:11.3f} "
              f"{t['spearman_delta']:+.4f} [{t['spearman_ci'][0]:+.4f}, {t['spearman_ci'][1]:+.4f}] "
              f"{t['pearson_delta']:+.4f} [{t['pearson_ci'][0]:+.4f}, {t['pearson_ci'][1]:+.4f}] "
              f"{r['random_dimension_null']['p_value_spearman']:6.3f} {adjusted[m]:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
