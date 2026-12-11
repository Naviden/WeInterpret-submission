# WeInterpret: Lexical Annotation and Evaluation of Embedding Coordinates

Replication package for the journal manuscript by Navid Nobani, Filippo Pallucchini and Fabio Mercorio. WeInterpret leaves the supplied vectors unchanged and assigns WordNet relations to their coordinates. These labels are hypotheses about **differences between word pairs**, not established meanings of individual coordinates.

The paper tests four different questions:

| Question | What the paper found |
|---|---|
| Are selected word lists readable? (§5.1) | Participants identified the intruder in 87.0% of trials on 30 manually selected lists. This does not test whether a label belongs on a particular coordinate. |
| Given a relation, can we select informative coordinates? (§5.2) | The selected coordinates beat matched random choices in SPINE and POLAR for both encoders and in one native space. This did not establish general superiority over the representations' own labels. |
| Given a coordinate, is its released label specific to it? (§5.3) | No reliable advantage over five matched coordinates. Of 128 randomly sampled axes per model, only 33 MiniLM and 32 MPNet axes had a sampled label testable in any held-out frame. Untestable labels were not counted as failures. |
| Does rescaling annotated coordinates help downstream? (§5.5) | Classification and semantic similarity showed no reliable gain over the random controls after correction. |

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
| Table 3: released coordinate–label specificity | `python reproduce.py --table 3` | Compare released labels on assigned versus matched coordinates; recompute crossed-bootstrap intervals and evaluability. |
| Table 4: neighbourhood preservation | `python reproduce.py --table 4` | Recompute four rows from 20,000 query summaries. |
| Table 5: classification | `python reproduce.py --table 5` | Render changes in accuracy and macro-F1 from 31 archived cells. |
| Table 6: semantic similarity | `python reproduce.py --table 6` | Subtract baseline correlations and recompute Holm correction; display recorded intervals. |
| Table 7: cumulative ablation | `python reproduce.py --table 7` | Average the archived model × vocabulary × ablation-step measurements. |
| Table 8: parameter sensitivity | `python reproduce.py --table 8` | Average split-level AUC at each setting, including the random reference. |
| Table 9: extension beyond nouns | `python reproduce.py --table 9` | Recompute stability, relation recovery and class-coverage summaries. |
| Table 10: full classification results | `python reproduce.py --table 10` | Report the 31 cells with their recorded intervals and recomputed Holm correction. |
| Table 11: rebuilt RSCA and raw-count labels | `python reproduce.py --table 11` | Compare each method's assigned coordinates with the same matched alternatives. |
| Appendix F: RSCA versus raw counts | `python -m coordinate_specificity.reproduce --table appendix` | Compare methods only on coordinate–frame combinations evaluable for both; report coverage and label diversity. |
| Original word-intrusion study | `python scripts/intruder_summary.py` | Recompute accuracy, median and agreement from pooled counts, and each model judge's accuracy from its item scores. No respondent records are distributed. |
| Results reported in prose (§§5.2, 6) | `python text_results/reproduce.py` | Recover absolute native AUCs for RSCA, raw counts and chance control; distinguish choosing the untuned setting from obtaining no classification change. |

These commands require no API keys, model downloads or participant data. They reproduce table-level results, not new predictions: for example, Table 10's paired bootstrap intervals are recorded outputs, whereas the Table 3 and 11 intervals are recomputed. See the [data notices](DATA_NOTICES.md), [specificity test](coordinate_specificity/README.md) and [geometry, rotation and case checks](extra_analysis/README.md). Use `--json` with `reproduce.py` for full precision.

## Method and optional model runs

The original mappings are in [data/mappings](data/mappings/), with one-based dimension indices. The 97.9–100% coverage in §5.4 concerns 30 mappings (six sentence encoders × five dataset vocabularies); it is not the percentage of labels validated in §5.3. The distribution includes both the historical dataset mapping procedure and the deterministic WordNet path implementation used in the relation comparisons. The latter is not a byte-identical substitute for the former. Figure 1 is a method schematic, not an empirical result.

For code tests and the optional model-level workflows, install `requirements.txt` inside the virtual environment. Some model/dataset/figure workflows also require relevant packages from `requirements-extra.txt`. From the root:

```sh
python -m pytest -q tests
python scripts/prepare_seed_inputs.py
python scripts/build_mapping.py --dataset 20NG --models all-MiniLM-L6-v2 --out results/rebuilt_20ng
```

The last command needs WordNet and the encoder available locally or downloaded separately. It writes the reconstruction under `results/`, leaving the archived mapping untouched. The full 1,037-word 20 Newsgroups list is included. Only the documented 1,000-word subset of the original 1,343-word Emotion list was recovered; do not describe a reconstructed list as identical.

The relation-mapping, classification and STS-B drivers live in `experiments/relation_comparison/`, `experiments/classification/` and `experiments/semantic_similarity/`. For the exploratory STS-B calibration in §4 and Appendix E, [scripts/calibration](scripts/calibration/) contains the original grid procedure, and [scripts/calibration_dev](scripts/calibration_dev/) the development-only check. Neither procedure is a test of label specificity. Configurations, dataset expectations and pinned revisions where available are in `configs/`.

External corpora, encoders, fitted transforms and the historical classifier are not redistributed. A fit with the archived vocabulary and base encoders is not necessarily the archived fit. For Figure 2, `python -m experiments.shap_case_study.run --retrain` generates SHAP components for a newly fitted classifier with the external inputs. The offline checks verify the available archival numbers; they do not regenerate an identical figure or redetermine the archived random reference interval.

## Scope and licence

This package is limited to the journal manuscript. It includes the word-intrusion stimuli and pooled human counts, not participant-level responses. The [interactive demo](https://weinterpret-demo.netlify.app/) also hosts the original lexical mappings.

Original project software retains the existing [MIT licence](LICENSE). That licence does not replace the terms of third-party resources. The [WordNet notice](licenses/WordNet-3.0.txt) accompanies the lexical materials. See [data notices](DATA_NOTICES.md).
