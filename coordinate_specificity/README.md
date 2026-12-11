# Do the released labels distinguish their assigned coordinates?

Section 5.3, Table 3, Appendix F and Table 11 start with a randomly sampled **coordinate** and one of its labels. This reverses the direction of Tables 1–2, which start with a relation and select coordinates. A label denotes a contrast between words: the observable is an absolute difference along one coordinate, not the activation of a word in isolation.

## Reproduce the results offline

From the repository root, with NumPy installed:

```sh
python -m coordinate_specificity.reproduce --table 3
python -m coordinate_specificity.reproduce --table appendix
python -m coordinate_specificity.replay
```

The second command prints Table 11, four *paired* RSCA–raw-count contrasts on their common evaluable coordinate–frames, exclusion counts, and sampled/evaluable label diversity. Append `--json` to a table command for full precision. These checks are read-only and do not download data, fit a model or use a judge.

The released-label advantage on the evaluable subset was +0.0087 AUC (MiniLM-L6) and +0.0053 (MPNet); neither crossed-bootstrap interval excluded zero. Only 33/128 and 32/128 sampled coordinates, respectively, were testable in any frame. Failure to obtain enough held-out pairs is **not** evidence that the label is wrong. The raw-count comparison assigned only three and five distinct sampled labels, respectively; its greater coverage does not demonstrate higher specificity.

## What is actually recomputed?

- **Measure:** `measurements.csv` has 7,680 attempted coordinate × frame × annotation rows. A successful row contains the original rank AUCs for the assigned coordinate and all five matched coordinates. An unsuccessful row has an explicit reason and no AUC. The table command recomputes control means, within-coordinate differences, equally weighted frame means, intervals, common-support contrasts and coverage. It does not read any precomputed paper-level averages or intervals.
- **Uncertainty:** 10,000 draws resample both entire vocabulary frames and sampled coordinates, independently, preserving the original sampled axis order (NumPy PCG64 seed 20261211). The two primary intervals are individually 97.5% for nominal 95% familywise coverage. Secondary intervals are unadjusted 95%. Neither the 1,280 slots per method/model nor the many word pairs are independent replicates.
- **Assignments:** `assignments.json` contains the 128 sampled axes per model, in original draw order, their five fixed controls, and one relation per annotation method. Indices here are **zero-based**; the released mappings are one-based. The first draw was uniform over all dimensions; controls were sampled from the 12 closest other dimensions based on standardized log discovery-coordinate SD and top-5%-difference rate. Shared labels were allowed. The primary method draws from the released 20NG assignments. The two secondary methods rebuild RSCA (top 5%, strict count cutoff >100, RSCA within 0.01 of the maximum) or sample among raw-count maximizers on the same supported rows.
- **Items:** `panels.json` stores the ordered, disjoint held-out noun lists and one copy of each of the 321 matched word-pair panels. They contain 3,918 vocabulary items and no participant data. Within a frame of length *n*, the integer pair IDs index `numpy.triu_indices(n,1)` in order. All pairs in these noun frames have a WordNet path. A positive carries the exact adjacent relation; a negative is a noncarrier matched on path length, full-vector cosine distance and summed WordNet lemma frequency. Pairs are one-to-one within a panel; a panel needs at least ten, at most 60 positive pairs and absolute standardized mean differences ≤0.10 on both numerical covariates. Failed cases were not replaced. Pair panels are reused on all coordinates assigned the same relation within a model/frame.
- **Provenance:** `provenance.json` records input digests and fingerprints of the original locked protocol, design and per-frame archives. `replay` verifies the checksums, released RSCA draws against the actual 20NG CSVs, disjointness against the 1,037 discovery words, and correspondence between evaluable measurement rows and sampled pair panels. This was a locked secondary analysis on frames used in earlier work, not a preregistered study on a previously untouched corpus.

The original [locked protocol](PROTOCOL.md) is supplied byte-for-byte, including its prospective wording and instructions about the scope of the analysis at that time. The checksum identifies that document; it does not establish a public, timestamped preregistration.

## Optional independent check from vectors

To re-score individual matched pairs rather than trust the AUC columns, use **one** of the commands below, with the indicated model and corresponding local input:

```sh
python -m coordinate_specificity.replay --model mini --vectors /path/to/ordered_vectors.npy
python -m coordinate_specificity.replay --model mpnet --encoder /path/to/local/snapshot
```

The `.npy` matrix must contain the 3,918 held-out words in ascending frame order (931–940), then in the exact order of each frame's `words` array. The optional encoder mode additionally requires sentence-transformers and a local snapshot. It uses unmodified individual word strings on CPU, batch size 128, without additional normalization. Local model identifiers and the public reconstruction revisions are:

| Short ID | sentence-transformers encoder | Revision |
|---|---|---|
| mini | all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| mpnet | all-mpnet-base-v2 | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |

The check independently counts positive–negative score wins with half credit for ties and reports the maximum absolute difference and number outside the tolerance. The original cached vectors reproduce all 14,754 AUCs (one assigned plus five controls for each evaluable row). Fresh encoding can differ numerically by software, hardware or batch composition; any discrepancies are reported, not silently overridden. The original historical encoder revisions for **constructing the released mappings** are unknown. Neither weights nor the large historical embedding banks are distributed.

## Optional independent check of discovery labels and controls

This separate command rebuilds the annotation candidates and coordinate controls, not the held-out AUCs. Provide WordNet 3.0 already installed for NLTK and either the discovery-word vectors or the corresponding local pinned encoder snapshot:

```sh
python -m coordinate_specificity.discovery --model mini --vectors /path/to/20ng_vectors.npy
python -m coordinate_specificity.discovery --model mpnet --encoder /path/to/local/snapshot
```

In this command, the vector matrix contains **1,037 discovery words**, in the exact order of [the published 20NG word list](../data/seed_words/list_all_words_for_20N.json), not the evaluation vocabulary. For all 537,166 unordered pairs, the code rebuilds WordNet path-edge multiplicities and coordinate top-5% flags, then applies the same count filter and RSCA normalization as the study. It recovers the *released* candidates from the original CSV instead of claiming to regenerate the historical release. It compares all three full candidate graphs with the archived SHA-256 digests and verifies the 128 sampled dimensions, their 640 control selections and their sampled labels. A mismatch fails visibly. This optional replay requires NumPy, pandas, SciPy, NLTK and WordNet; only the local-encoder mode additionally needs sentence-transformers. It does not fetch models or corpora.
