# Numerical results in the main text

Run `python text_results/reproduce.py` from the package root (or add `--json`). It is offline, read-only and uses only the Python standard library.

- **Section 5.2:** Absolute AUC in the native encoders, choosing two coordinates per relation. The three stored scores per split average the same 25 held-out relations for RSCA, matched-random and raw-count selection. The command averages the ten split means per encoder. The archive calls the raw co-occurrence count method `frequency_only`; this is **not** an unrelated corpus-frequency heuristic. This relation-first, ten-split analysis is distinct from the five-split noun comparison in Appendix C and the coordinate-first test in Section 5.3.
- **Section 6:** The command counts validation choices equal to `(boost, dampen) = (1, 1)` and, separately, test cells with zero change in both accuracy and macro-F1. It joins the stored choices to the full-precision classification changes in `evidence/evidence.json` by model and dataset; it does not count displayed, rounded zeroes.

The inputs are 20 native split summaries and 31 validation settings. The optional exporter regenerates them from the original author-maintained release checkpoint listed in `DATA_NOTICES.md`; no relation names, predictions, examples, weights, participant responses or other conditions are copied. Source-file digests are indexed by the existing journal evidence exporter; `SHA256SUMS` pins the files in this release.
