"""Tables 5 and 10: classification changes from the per-cell results.

Applies Holm's correction over the 31 null p-values for macro-F1 and prints the
full table (Table 10) as text; with --tex, writes it as LaTeX.

    python -m experiments.classification.make_table [--tex tables/classification.tex]
"""

from __future__ import annotations

import argparse
import json
import os

from experiments.classification import run as cls

SHORT = {"20_newsgroups": "20NG", "banking77": "Banking77", "emotion": "Emotion",
         "sms_spam": "SMS Spam", "trec": "TREC"}


def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values, monotone, capped at 1."""
    keys = sorted(pvalues, key=pvalues.get)
    m, running, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def rows(cfg: dict, results_dir: str) -> list[dict]:
    found = {}
    for dataset, model in cls.cells(cfg):
        path = os.path.join(results_dir, cls.cell_filename(dataset, model))
        if not os.path.exists(path):
            raise SystemExit(f"missing result: {path}")
        found[(dataset, model)] = json.load(open(path, encoding="utf-8"))
    adjusted = holm({k: r["random_dimension_null"]["p_value_f1"] for k, r in found.items()})
    order = list(SHORT)
    keys = sorted(found, key=lambda c: (list(cfg["models"]).index(c[1]), order.index(c[0])))
    out = []
    for dataset, model in keys:
        r = found[(dataset, model)]
        t = r["tuned"]
        out.append({"dataset": dataset, "model": model,
                    "acc": t["test_acc_delta_pp"], "acc_ci": t["acc_ci"],
                    "f1": t["test_f1_delta_pp"], "f1_ci": t["f1_ci"],
                    "cell": t["selected_cell"], "p": r["random_dimension_null"]["p_value_f1"],
                    "p_holm": adjusted[(dataset, model)]})
    return out


def fmt_ci(v, ci):
    return f"${v:+.2f}$ {{\\scriptsize[${ci[0]:+.2f}$, ${ci[1]:+.2f}$]}}"


def latex(table_rows: list[dict]) -> str:
    lines = ["\\begin{tabular}{@{}llllrr@{}}", "\\toprule",
             "Model & Dataset & $\\Delta$Acc [95\\% CI] & $\\Delta$F1 [95\\% CI] & $p$ & $p_{\\text{Holm}}$\\\\",
             "\\midrule"]
    last = None
    for r in table_rows:
        model = r["model"].split("/")[-1]
        if last is not None and model != last:
            lines.append("\\midrule")
        label = model if model != last else ""
        last = model
        lines.append(f"{label} & {SHORT[r['dataset']]} & {fmt_ci(r['acc'], r['acc_ci'])} & "
                     f"{fmt_ci(r['f1'], r['f1_ci'])} & {r['p']:.3f} & {r['p_holm']:.3f}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=cls.CONFIG)
    parser.add_argument("--results", default=cls.OUT_DIR)
    parser.add_argument("--tex", default=None)
    args = parser.parse_args(argv)
    table_rows = rows(cls.load_config(args.config), args.results)
    print(f"{'model':38s} {'dataset':10s} {'dAcc [95% CI]':>24s} {'dF1 [95% CI]':>24s} {'p':>6s} {'p_Holm':>6s}")
    for r in table_rows:
        print(f"{r['model'].split('/')[-1]:38s} {SHORT[r['dataset']]:10s} "
              f"{r['acc']:+6.2f} [{r['acc_ci'][0]:+.2f}, {r['acc_ci'][1]:+.2f}] "
              f"{r['f1']:+6.2f} [{r['f1_ci'][0]:+.2f}, {r['f1_ci'][1]:+.2f}] {r['p']:6.3f} {r['p_holm']:6.3f}")
    if args.tex:
        os.makedirs(os.path.dirname(os.path.abspath(args.tex)), exist_ok=True)
        open(args.tex, "w", encoding="utf-8").write(latex(table_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
