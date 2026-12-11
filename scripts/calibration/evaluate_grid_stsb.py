"""Calibration (Section 4): score each grid mapping on the first 100 STS-B test pairs.

For every mapping of the (rho, tau, delta) grid and every (boost, dampen)
setting, the dimensions flagged by the sentence pair's tokens are boosted and
the others dampened; Pearson and Spearman correlations with the gold scores are
compared with the untuned embeddings. A random-dimension score with the same
number of dimensions per pair is recorded alongside (one random draw).
Writes results/calibration/grid_stsb.csv.

    python scripts/calibration/evaluate_grid_stsb.py
"""

import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
import numpy as np
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
import re
import json
from pathlib import Path
import sys
import os
import random
import torch
from transformers import AutoTokenizer, AutoModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import src.functions as fn

# Configuration
directory_path = os.path.join(ROOT, 'results', 'calibration', 'mappings')   # <model>/<model>_V63_<rho>_<tau>_<delta>.csv
emb_models = [
    "bhadresh-savani/roberta-base-emotion",
    "all-mpnet-base-v2",
    "all-distilroberta-v1",
    "all-MiniLM-L12-v2",
]

boost_list = [1.0, 1.2, 1.5, 1.8, 2.0]
dampen_list = [0, 0.2, 0.5, 0.8, 1.0]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Inline English stopwords
stop_words = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
    'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
    'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
    'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're',
    've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn',
    "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't",
    'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn',
    "wouldn't"
}

def get_model_and_encode_func(model_name):
    if model_name == 'bhadresh-savani/roberta-base-emotion':
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()

        def encode_roberta(texts, convert_to_tensor=False):
            if isinstance(texts, str):
                texts = [texts]
                single_input = True
            elif isinstance(texts, list) and all(isinstance(t, str) for t in texts):
                single_input = False
            else:
                raise ValueError("text input must be of type str or List[str]")

            encoded = tokenizer(texts, return_tensors="pt", truncation=True, padding=True).to(device)
            with torch.no_grad():
                outputs = model(**encoded)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]
                embeddings = cls_embeddings.cpu().numpy()

            result = embeddings[0] if single_input else embeddings
            if convert_to_tensor:
                result = torch.tensor(result).to(device)
            return result

        return model, encode_roberta
    else:
        model = SentenceTransformer(model_name)
        return model, model.encode


def simple_tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def embedding_tuning(embedding, dimensions, boost=1.8, dampen=1.0):
    """Modify embedding: boost selected dims, dampen others."""
    dimensions = [x - 1 for x in dimensions]  # Convert to 0-indexed
    modified_embedding = embedding.copy()
    for i,_ in enumerate(modified_embedding):
        if i in dimensions:
            modified_embedding[i] *= boost
        else:
            modified_embedding[i] *= dampen
    return modified_embedding


def get_flagged_dims_semantic(sentence, encode_func, interpretation_embeddings, interpretations, interpretation2dims, threshold=0.7):
    dims = set()
    tokens = [t for t in simple_tokenize(sentence) if t not in stop_words]
    if not tokens:
        return []
    for token in tokens:
        token_embedding = encode_func(token, convert_to_tensor=True)
        cos_scores = util.cos_sim(token_embedding, interpretation_embeddings)[0]
        matched_idxs = (cos_scores >= threshold).nonzero(as_tuple=True)[0].tolist()
        matched_interps = [interpretations[i] for i in matched_idxs]
        for interp in matched_interps:
            dims.update(interpretation2dims.get(interp, []))
    return list(dims)


def evaluate_original_model(model_name, top_N=100):
    print(f"Evaluating original {model_name}...")
    dataset = load_dataset("stsb_multi_mt", name="en", split="test")
    model, encode_func = get_model_and_encode_func(model_name)
    s1, s2 = dataset["sentence1"][:top_N], dataset["sentence2"][:top_N]
    gold = np.array(dataset["similarity_score"][:top_N]) / 5.0
    emb1 = encode_func(s1, convert_to_tensor=True)
    emb2 = encode_func(s2, convert_to_tensor=True)
    cos_scores = util.cos_sim(emb1, emb2).diag().cpu().numpy()
    return pearsonr(cos_scores, gold)[0], spearmanr(cos_scores, gold)[0]


def evaluate_modified_model(peculiar_df, model_name, boost=1.8, dampen=1.0, N_sample=100, include_random=True):
    print(f"Evaluating modified {model_name} | Boost: {boost}, Dampen: {dampen}")
    model, encode_func = get_model_and_encode_func(model_name)
    dataset = load_dataset("stsb_multi_mt", name="en", split=f"test[:{N_sample}]")

    interpretations = pd.unique(peculiar_df[["level_0", "level_1"]].values.ravel())
    interpretation_embeddings = encode_func(list(interpretations), convert_to_tensor=True)

    interpretation2dims = {}
    for _, row in peculiar_df.iterrows():
        dims = [int(x.strip()) for x in str(row["flagged_columns"]).split(",") if x.strip().isdigit()]
        for key in [str(row["level_0"]), str(row["level_1"])]:
            interpretation2dims.setdefault(key, set()).update(dims)

    cosine_scores_sem, cosine_scores_rand, gold_scores = [], [], []

    for s1, s2, gold in tqdm(zip(dataset["sentence1"], dataset["sentence2"], dataset["similarity_score"]), total=N_sample):
        emb1, emb2 = encode_func(s1), encode_func(s2)
        dims1 = get_flagged_dims_semantic(s1, encode_func, interpretation_embeddings, interpretations, interpretation2dims)
        dims2 = get_flagged_dims_semantic(s2, encode_func, interpretation_embeddings, interpretations, interpretation2dims)
        combined_dims = list(set(dims1).union(dims2))

        tuned_emb1 = embedding_tuning(emb1, combined_dims, boost=boost, dampen=dampen)
        tuned_emb2 = embedding_tuning(emb2, combined_dims, boost=boost, dampen=dampen)
        sim_sem = np.dot(tuned_emb1, tuned_emb2) / (np.linalg.norm(tuned_emb1) * np.linalg.norm(tuned_emb2) + 1e-8)
        cosine_scores_sem.append(sim_sem)

        if include_random:
            rand_dims = random.sample(range(len(emb1)), len(combined_dims))
            tuned_emb1_rand = embedding_tuning(emb1, rand_dims, boost=boost, dampen=dampen)
            tuned_emb2_rand = embedding_tuning(emb2, rand_dims, boost=boost, dampen=dampen)
            sim_rand = np.dot(tuned_emb1_rand, tuned_emb2_rand) / (np.linalg.norm(tuned_emb1_rand) * np.linalg.norm(tuned_emb2_rand) + 1e-8)
            cosine_scores_rand.append(sim_rand)

        gold_scores.append(gold / 5.0)

    cosine_scores_sem = np.array(cosine_scores_sem)
    gold_scores_np = np.array(gold_scores)
    pearson_sem, spearman_sem = pearsonr(cosine_scores_sem, gold_scores_np)[0], spearmanr(cosine_scores_sem, gold_scores_np)[0]

    if include_random:
        cosine_scores_rand = np.array(cosine_scores_rand)
        pearson_rand, spearman_rand = pearsonr(cosine_scores_rand, gold_scores_np)[0], spearmanr(cosine_scores_rand, gold_scores_np)[0]
    else:
        pearson_rand = spearman_rand = None

    return pearson_sem, spearman_sem, pearson_rand, spearman_rand


def main():
    results = []
    for model_name in emb_models:
        print(f"\n{'=' * 50}\nProcessing model: {model_name}\n{'=' * 50}")
        try:
            orig_pearson, orig_spearman = evaluate_original_model(model_name)
        except Exception as e:
            print(f"Error: {e}\n >>>> orig_pearson and orig_spearman are considered as None ")
            orig_pearson, orig_spearman = None, None

        directory_temp = Path(directory_path) / model_name.split("/")[-1]
        peculiars = list(directory_temp.glob('*.csv'))

        for peculiar_df_path in peculiars:
            print(f"\nProcessing peculiar file: {peculiar_df_path}")
            try:
                peculiar_df = fn.load_peculiar_table_for_grid(peculiar_df_path)
            except Exception as e:
                print(f"Could not load peculiar table for {peculiar_df_path}: {e}")
                continue

            for boost in boost_list:
                for dampen in dampen_list:
                    try:
                        p_sem, s_sem, p_rand, s_rand = evaluate_modified_model(peculiar_df, model_name, boost, dampen)
                    except Exception as e:
                        print(f"Error evaluating with boost={boost}, dampen={dampen}: {e}")
                        p_sem, s_sem, p_rand, s_rand = None, None, None, None

                    results.append({
                        "model_name": model_name,
                        "peculiar_df_path": str(peculiar_df_path),
                        "boost": boost,
                        "dampen": dampen,
                        "original_pearson": orig_pearson,
                        "original_spearman": orig_spearman,
                        "modified_pearson_sem": p_sem,
                        "modified_spearman_sem": s_sem,
                        "modified_pearson_rand": p_rand,
                        "modified_spearman_rand": s_rand,
                        "diff_pearson_sem": p_sem - orig_pearson if p_sem and orig_pearson else None,
                        "diff_spearman_sem": s_sem - orig_spearman if s_sem and orig_spearman else None,
                        "diff_pearson_rand": p_rand - orig_pearson if p_rand and orig_pearson else None,
                        "diff_spearman_rand": s_rand - orig_spearman if s_rand and orig_spearman else None,
                    })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(ROOT, "results", "calibration", "grid_stsb.csv"), index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    results = main()
