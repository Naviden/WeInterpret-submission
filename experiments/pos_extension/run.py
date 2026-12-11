"""Appendix, extension beyond nouns: Parts A and D; Parts B and C use the stability and relation-comparison runners.

    python -m experiments.pos_extension.run coverage
    python -m experiments.pos_extension.run gate
    python -m experiments.mapping_stability.run --config pos_extension/mapping_stability_nouns.yaml --results results/pos_extension/mapping_stability_nouns
    python -m experiments.mapping_stability.run --config pos_extension/mapping_stability_posx.yaml  --results results/pos_extension/mapping_stability_posx
    python -m experiments.relation_comparison.run --config pos_extension/relation_comparison_nouns.yaml --results results/pos_extension/relation_comparison_nouns
    python -m experiments.relation_comparison.run --config pos_extension/relation_comparison_posx.yaml  --results results/pos_extension/relation_comparison_posx
    python -m experiments.pos_extension.analyze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DESIGN = os.path.join(ROOT, "configs", "pos_extension", "design.yaml")
OUT = os.path.join(ROOT, "results", "pos_extension")


def frames() -> dict[str, list[str]]:
    from src.data.vocabulary import pos_extended_lemmas, wordnet_noun_lemmas
    design = yaml.safe_load(open(DESIGN, encoding="utf-8"))["frames"]["stability_and_gate"]
    built = {"N": sorted(set(wordnet_noun_lemmas(2000))),
             "X": pos_extended_lemmas({k: int(v) for k, v in design["X_composition"].items()})}
    for arm, frame in built.items():
        digest = hashlib.sha256("\x1f".join(frame).encode()).hexdigest()
        if digest != design[f"{arm}_sha256"]:
            raise SystemExit(f"frame {arm} hash {digest} != frozen {design[f'{arm}_sha256']}")
    return built


def write(name: str, payload: dict) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path


def coverage() -> dict:
    """Part A: share of each class's concept names present in each frame."""
    from nltk.corpus import wordnet as wn

    from src.data.concept_vocabulary import derived_non_noun_forms
    spec = yaml.safe_load(open(os.path.join(ROOT, "configs/concepts/class_concepts.yaml")))
    built = frames()
    out = {}
    for dataset, payload in spec["datasets"].items():
        for cls in payload["classes"]:
            if cls.get("synsets"):
                terms, synsets = list(cls["terms"]), list(cls["synsets"])
            else:
                terms = [t for f in cls["concept_families"] for t in f["terms"]]
                synsets = [s for f in cls["concept_families"] for s in f["synsets"]]
            nouns = set(terms)
            derived = set()
            for identifier in synsets:
                nouns.update(l.name() for l in wn.synset(identifier).lemmas())
                derived.update(derived_non_noun_forms(identifier))
            row = {"n_noun_names": len(nouns), "n_derived_names": len(derived - nouns)}
            for arm, frame in built.items():
                present = set(frame)
                row[arm] = {"noun_names": len(nouns & present) / len(nouns),
                            "noun_plus_derived": len((nouns | derived) & present) / len(nouns | derived),
                            "present": sorted((nouns | derived) & present)}
            out[f"{dataset}|{cls['canonical_name']}"] = row
    return out


def gate() -> dict:
    from analysis import class_concept_mappability as ccm
    built = frames()
    return {"N": ccm.run(frame=built["N"], strategy="mfs", include_derived_forms=False),
            "X": ccm.run(frame=built["X"], strategy="mfs-posx", include_derived_forms=True)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["coverage", "gate"])
    args = parser.parse_args(argv)
    if args.part == "coverage":
        print(write("coverage.json", coverage()))
    else:
        print(write("gate.json", gate()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
