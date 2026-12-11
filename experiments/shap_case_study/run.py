"""Task 2: alignment of SHAP feature importance with WeInterpret senses (Figure 2).

A random forest (100 trees, random_state 42) classifies the [CLS] embeddings of
bhadresh-savani/roberta-base-emotion on the Emotion dataset; the fitted model is
data/shap/random_forest_model.joblib (pass --retrain to fit a new one). SHAP
values (TreeExplainer) are computed on the 2,000 test embeddings, coordinates
are ranked by mean |SHAP| for the class `sadness`, and for the ten highest-ranked
coordinates the cosine similarity between "sadness" and each of the
coordinate's sense words is computed with the same model through
SentenceTransformer (mean pooling). Coordinate k carries the senses of
dimension label k + 1 in the mapping file.

    python -m experiments.shap_case_study.run          # writes results/shap_case_study/
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from experiments.classification.run import reconstruct_sense_map

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "bhadresh-savani/roberta-base-emotion"
MAPPING = os.path.join(ROOT, "data", "mappings", "emotion", "roberta-base-emotion_emotion.csv")
CLASSIFIER = os.path.join(ROOT, "data", "shap", "random_forest_model.joblib")
OUT = os.path.join(ROOT, "results", "shap_case_study")
CLASS_IND = 0                      # "sadness"
TOP_N = 10


def cls_embeddings(split, tokenizer, model, shuffle=False):
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding
    loader = DataLoader(split, batch_size=32, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer), shuffle=shuffle)
    embeddings, labels = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"], attention_mask=batch["attention_mask"])
            embeddings.extend(out.last_hidden_state[:, 0, :].cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())
    return np.array(embeddings), np.array(labels)


def main(argv=None) -> int:
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer, util
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)

    dataset = load_dataset("dair-ai/emotion")
    label_names = dataset["train"].features["label"].names
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    tokenized = dataset.map(lambda ex: tokenizer(ex["text"], truncation=True), batched=True)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    test_x, test_y = cls_embeddings(tokenized["test"], tokenizer, model)

    if args.retrain:
        from sklearn.ensemble import RandomForestClassifier
        train_x, train_y = cls_embeddings(tokenized["train"], tokenizer, model, shuffle=True)
        classifier = RandomForestClassifier(random_state=42, n_estimators=100).fit(train_x, train_y)
    else:
        classifier = joblib.load(CLASSIFIER)
    print(f"test accuracy: {(classifier.predict(test_x) == test_y).mean():.3f}")

    shap_values = shap.TreeExplainer(classifier).shap_values(test_x)          # (n_test, 768, n_classes)
    shap.summary_plot(shap_values[..., CLASS_IND], test_x, max_display=TOP_N, show=False)
    plt.savefig(os.path.join(OUT, "shap_summary_sadness.png"), dpi=200, bbox_inches="tight")
    plt.close()

    importance = np.abs(shap_values[..., CLASS_IND]).mean(0)
    top = [int(i) for i in np.argsort(importance)[::-1][:TOP_N]]
    sense_map = reconstruct_sense_map(MAPPING, 768, 10)
    encoder = SentenceTransformer(MODEL)
    target = encoder.encode(label_names[CLASS_IND], convert_to_tensor=True)
    rows = []
    for coordinate in top:
        for sense in sense_map[coordinate + 1]:
            score = util.pytorch_cos_sim(target, encoder.encode(sense, convert_to_tensor=True)).item()
            rows.append({"coordinate": coordinate, "sense": sense, "cosine": score})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "sense_similarity_sadness.csv"), index=False)
    print("top coordinates by mean |SHAP| for sadness:", top)
    print(table.groupby("coordinate", sort=False)["cosine"].median().round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 0.4 * TOP_N))
    for position, coordinate in enumerate(top[::-1]):
        scores = table[table["coordinate"] == coordinate]["cosine"].values
        ax.hlines(position, -1, 1, color="lightgray", linewidth=1, zorder=1)
        ax.scatter(scores, [position] * len(scores), color="green", s=12, zorder=2)
        ax.scatter([np.median(scores)], [position], color="red", marker="x", s=40, zorder=3)
    ax.set_yticks(range(TOP_N))
    ax.set_yticklabels([",".join(sense_map[c + 1]) for c in top[::-1]], fontsize=6)
    ax.set_xlabel("Cosine score")
    ax.set_title(f"Predicted class: {label_names[CLASS_IND]}, Top {TOP_N} Features")
    plt.savefig(os.path.join(OUT, "sense_similarity_sadness.png"), dpi=200, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
