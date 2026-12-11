# WeInterpret: journal replication package

Code and numerical evidence for *WeInterpret: A Model-Agnostic Framework for Dimension-Level Interpretation of Word Embeddings*. Start with the table checks below. They run offline, need no API keys, and use the recorded experiments: they do not train models or recruit participants.

## Reproduce the paper tables

Use Python 3.11 in a virtual environment. For the offline checks only NumPy is needed; if the specified version is already installed, skip the installation step.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python verify_paper.py
```

| Journal result | Command from the repository root | What the command does |
|---|---|---|
| Table 1: interpretation methods | `python reproduce.py --table 1` | Recompute paired AUC differences and corrected intervals. |
| Table 2: matched random coordinates | `python reproduce.py --table 2` | Recompute six contrasts and corrected intervals. |
| Table 3: neighbourhood preservation | `python extra_analysis/reproduce.py --repo .` | Recompute four rows from 20,000 query summaries; separately check coverage and the rotation comparison. |
| Table 4: classification | `python reproduce.py --table 4` | Render changes in accuracy and macro-F1 from 31 archived cells. |
| Table 5: semantic similarity | `python reproduce.py --table 5` | Subtract baseline correlations and recompute Holm correction; display recorded intervals. |
| Table 6: cumulative ablation | `python reproduce.py --table 6` | Average the archived model × dataset × ablation-step measurements. |
| Table 7: parameter sensitivity | `python reproduce.py --table 7` | Average split-level AUC at each setting, including the random reference. |
| Table 8: extension beyond nouns | `python reproduce.py --table 8` | Recompute stability, relation recovery and class-coverage summaries. |
| Table 9: full classification results | `python reproduce.py --table 9` | Report the 31 cells with their recorded intervals and recomputed Holm correction. |
| Original word-intrusion study | `python scripts/intruder_summary.py` | Recompute accuracy, median and agreement from pooled counts, and each model judge's accuracy from its item scores. No respondent records are distributed. |

These are table-level replications, not new predictions. For example, Table 9's paired bootstrap intervals are recorded outputs; Table 1's intervals are recomputed. See [data notices](DATA_NOTICES.md) and [supporting analysis](extra_analysis/README.md) for precise distinctions. Use `--json` with `reproduce.py` for full precision. SHA-256 digests accompany actual numerical inputs, not just unavailable archives.

## Method and optional model runs

The original mappings are in `data/mappings/`, with one-based dimension indices. The distributed code includes both the historical dataset mapping procedure and the deterministic WordNet path implementation used in the relation comparisons. The latter is not a byte-identical substitute for the former. Figure 1 is a method schematic, not an empirical result.

For code tests and the optional model-level workflows, install `requirements.txt` inside the virtual environment. Some model/dataset/figure workflows also require relevant packages from `requirements-extra.txt`. From the root:

```sh
python -m pytest -q tests
python scripts/prepare_seed_inputs.py
python scripts/build_mapping.py --dataset 20NG --models all-MiniLM-L6-v2 --out results/rebuilt_20ng
```

The last command needs WordNet and the encoder available locally or downloaded separately. It writes the reconstruction under `results/`, leaving the archived mapping untouched. The full 1,037-word 20 Newsgroups list is included. Only the documented 1,000-word subset of the original 1,343-word Emotion list was recovered; do not describe a reconstructed list as identical.

The relation-mapping, classification and STS-B model drivers live in `experiments/relation_comparison/`, `experiments/classification/` and `experiments/semantic_similarity/`. Configurations, dataset expectations and pinned revisions where available are in `configs/`. External corpora, encoders, fitted transforms and the historical classifier are not redistributed. The fitted-transform code can refit if supplied with its vocabulary and base encoders; a refit is not the archived fit. For Figure 2, `python -m experiments.shap_case_study.run --retrain` generates SHAP components for a newly fitted classifier with the external inputs. The offline checks verify the available archival numbers; they do not regenerate an identical figure or redetermine the archived random reference interval.

## Scope and licence

This package is limited to the journal manuscript. It excludes the separate planned human study and later unpublished experiments. Historical study stimuli are separate from participant responses. The paired interval checks, pooled human results and geometry checks can all be reviewed without redistributing the latter.

Original project software retains the existing [MIT licence](LICENSE). That licence does not replace the terms of third-party resources. The [WordNet notice](licenses/WordNet-3.0.txt) accompanies the lexical materials. See [data notices](DATA_NOTICES.md).
