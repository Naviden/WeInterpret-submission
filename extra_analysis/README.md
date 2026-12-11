# JDSA: geometry, annotation coverage, and the native-basis diagnostic

Run from the root of the unpacked code package, offline:

```sh
python3 extra_analysis/reproduce.py --repo .
```

Requires only the Python 3.11+ standard library. The command recomputes **Table 4** from 20,000 query summaries, recounts the 30 original mapping CSVs in `data/mappings`, recomputes the original-versus-rotation gloss NPMI comparison, and checks the SHAP and Banking77 numerical summaries. It prints results and exits nonzero if they disagree with the archived values or paper rounding. If using this directory alone, omit `--repo .`; coverage ranges are then checked from archived per-map counts rather than recounted from source maps. No downloads, model training, participant records, raw text, participant/word IDs, or predictions are needed. For Table 4 alone in machine-readable form, use `python reproduce.py --table 4 --json` from the package root. The assignment-specificity tests in Tables 3 and 11 are separate: see [coordinate specificity](../coordinate_specificity/README.md).

| Result | Numerical inputs shipped here | What is reproduced |
|---|---|---|
| Table 4: neighbourhood preservation | `geometry_queries.csv.gz`, `geometry_expected.csv` | Four rows × 5,000 queries. Each record contains only encoder, space, the three neighbourhood intersection sizes, and the full cosine-ranking correlation. Retention is intersection/10; Jaccard at each k is intersection/(2k − intersection), then averaged over queries. |
| Annotation coverage | `coverage.csv`, plus the package's original mapping CSVs | Six encoders × five vocabulary sets. For each file, checks its SHA-256, counts ordered adjacent endpoint pairs, labelled one-based dimensions and assignments, and calculates the median over labelled dimensions and assignment share of the top ceil(0.10 × total dimensions). Not an estimate of correctness. |
| Rotation diagnostic | `gloss_npmi.csv` | Top-five-label WordNet gloss co-occurrence, one fixed vocabulary. Native versus 30 distinct bases for each of three encoders. Five nominal seeds repeat identical scores for every model and draw; the extraction verifies this exactly before taking one score per distinct basis. No claim about independent replications, relation AUC, or human interpretability. |
| SHAP, sadness only | `case_checks.json` | Rank correlation and top-ten mean from original ten numerical medians in decreasing SHAP importance order. The mean, central reference interval and tail count for 10,000 matched random sets are **archived aggregates**, not regenerated draws. |
| Banking77/MultiQA | `case_checks.json` | Recomputes the CPU accuracy and macro-F1 changes from the baseline/selected percentages, and checks original versus CPU results. This does not retrain the classifier or explain why the two executions differed. |

### Input identities and optional deeper rebuild

`provenance.json` identifies the archived sources, native geometry inputs, fitted transforms, rotation run commit/configuration, and archive with full SHA-256 digests. Its manuscript checksum identifies the **historical TeX source used for extraction**, not the revised journal PDF. The underlying geometry measurements are unchanged; “Cosine neighbours before and after transformation” is now Table 4. Each of the 30 mapping hashes appears in `coverage.csv`; `gloss_npmi.csv` preserves all 465 contributing record digests. No original notebooks or off-paper outcome fields are needed to run the reviewer command.

The shipped query summaries were recomputed from the two original 97,204-row embedding matrices and the four hash-matched SPINE/POLAR transformations (not refitted). Sampling uses the sorted indices from NumPy's seed-20261124 draw of 5,000 rows without replacement; each query has 4,999 candidates, excluding itself. Rankings use cosine, average ranks for ties, and the original top-50 partial sort followed by a stable local sort. The optional lower-level calculation requires NumPy and SciPy plus the two external frozen native matrices named in `provenance.json` (not redistributed here):

```sh
python3 extra_analysis/geometry.py --native-dir PATH_TO_FROZEN_MATRICES --transforms-dir data/fitted_spaces --output rebuilt_queries.csv.gz
python3 extra_analysis/reproduce.py --repo . --queries rebuilt_queries.csv.gz
```

The geometry command refuses to overwrite a file and rejects hash-mismatched inputs. Numerical equivalence, not the compressed-file hash across Python/BLAS versions, is tested. To check hashes of the files distributed in this directory, run `shasum -a 256 -c SHA256SUMS` from inside it. The original source-archive exporter, `extract.py`, is included to document exactly how the paper-scope rows were selected. It requires the author archives and a prepared output directory, **not** needed for the reviewer commands:

```sh
python3 extra_analysis/extract.py --workspace AUTHOR_WORKSPACE --original ORIGINAL_RESEARCH_CHECKOUT --release RELEASE_CHECKOUT --output EXISTING_OUTPUT_DIR --manuscript MANUSCRIPT_TEX
```
