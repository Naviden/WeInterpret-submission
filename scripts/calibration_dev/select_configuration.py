"""Development-only calibration (Section 4): select (rho, tau, delta) on each set of pairs by the rule
fixed in configs/calibration_dev.yaml.

    python scripts/calibration_dev/select_configuration.py
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = (5.0, 100, 0.01)


def select(df):
    score = df.groupby(["rho", "tau", "delta"])["diff_pearson"].median()
    best = score.max()
    tied = sorted(score.index[(best - score) <= 1e-9])
    if PAPER in tied:
        pick = PAPER
    else:
        pick = sorted(tied, key=lambda c: (c[1] != 100, c[0], c[2]))[0]
    return score.sort_values(ascending=False), tied, pick


def main():
    df = pd.read_csv(os.path.join(ROOT, "results", "calibration_dev", "grid_scores.csv"))
    print("points per model:", df[df.split == "dev_all"].groupby("model")[["rho", "tau", "delta"]].apply(lambda g: len(g.drop_duplicates())).to_dict())
    for split in ["dev_all", "dev_first100", "test_first100"]:
        score, tied, pick = select(df[df.split == split])
        print(f"\n== {split}: selected {pick}; tie set ({len(tied)}): {tied}")
        print("   decision:", "same as paper" if pick == PAPER else "different from paper")
        print("   top 6:\n" + score.head(6).to_string(float_format=lambda v: f"{v:+.6f}"))
        print(f"   paper point rank: {list(score.index).index(PAPER) + 1} of {len(score)}, score {score[PAPER]:+.6f}")
        for k in ["rho", "tau", "delta"]:
            print(f"   median by {k}:", df[df.split == split].groupby(k)["diff_pearson"].median().round(5).to_dict())
        print("   range of point medians:", round(score.min(), 5), "to", round(score.max(), 5))


if __name__ == "__main__":
    main()
