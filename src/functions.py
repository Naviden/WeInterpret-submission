"""Functions of the mapping pipeline used to build the mapping files (scripts/build_mapping.py),
the calibration and ablation mappings, and the intruder lists."""

import itertools
import os
import random
import shelve

import numpy as np
import pandas as pd
import torch
from nltk.corpus import wordnet
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from src import config

device = "cpu"


def word_pair_frame(words):
    """All unordered pairs of the seed words, in the order of the list."""
    pairs = []
    for word1, word2 in itertools.combinations(words, 2):
        pair = f"{word1}_{word2}" if word1 < word2 else f"{word2}_{word1}"
        pairs.append({"pair": pair, "word1": word1, "word2": word2})
    return pd.DataFrame(pairs)


def overlapping_pairs(lst):
    """Returns overlapping pairs from a given list."""
    return [lst[i:i+2] for i in range(len(lst) - 1)]


def get_top_n_perc(data, n):
    """1-based indices of the entries at or above the (100 - n)th percentile."""
    threshold = np.percentile(data, 100-n)
    top_indices = np.where(data >= threshold)[0]
    return [i + 1 for i in top_indices]


def elementwise_abs_diff(vec1, vec2):
    return np.abs(np.array(vec1) - np.array(vec2))


def load_peculiar_table_for_grid(path):
    return pd.read_csv(path, usecols=['level_0', 'level_1', 'flagged_columns'])


def filter_high_variance_rows(df, threshold=1):
    """Rows whose variance over the dimension columns exceeds `threshold`, and every row's variance."""
    row_variances = df[df.columns[2:]].var(axis=1)
    return df[row_variances > threshold], row_variances


def create_max_variance_dataset(df, variances, top_n=None, percentile=None):
    """The `top_n` rows of largest variance (or those above a variance percentile)."""
    if top_n is not None:
        # Select top N rows with highest variance
        top_indices = variances.nlargest(top_n).index
        max_variance_df = df.loc[top_indices]
        print(f"\nCreated dataset with top {top_n} highest variance rows")
    elif percentile is not None:
        # Select rows above a certain percentile of variance
        threshold = np.percentile(variances, percentile)
        max_variance_mask = variances >= threshold
        max_variance_df = df[max_variance_mask]
        print(f"\nCreated dataset with rows above {percentile}th percentile of variance")
        print(f"Variance threshold: {threshold:.2f}")
        print(f"Number of rows selected: {max_variance_mask.sum()}")
    else:
        # Default: select top 10% of rows with highest variance
        threshold = np.percentile(variances, 90)
        max_variance_mask = variances >= threshold
        max_variance_df = df[max_variance_mask]
        print(f"\nCreated dataset with rows above 90th percentile of variance")
        print(f"Variance threshold: {threshold:.2f}")
        print(f"Number of rows selected: {max_variance_mask.sum()}")
    
    return max_variance_df


def get_random_sense():
    """First lemma of a uniformly random WordNet noun or verb synset."""
    from nltk.corpus import wordnet as wn
    noun_synsets = list(wn.all_synsets(pos='n'))
    verb_synsets = list(wn.all_synsets(pos='v'))
    all_synsets = noun_synsets + verb_synsets

    if not all_synsets:
        return None

    synset = random.choice(all_synsets)
    return synset.lemmas()[0].name().replace('_', ' ')


def get_static_word_embedding(word, model_name="word2vec"):
    """
    Get the embedding of a word using Word2Vec, FastText, or GloVe.
    Downloads and caches the model on first use (caches via function attribute).
    """
    import gensim.downloader as api
    import torchtext

    if not hasattr(get_static_word_embedding, "_cache"):
        get_static_word_embedding._cache = {}

    if model_name not in get_static_word_embedding._cache:
        if model_name == "word2vec":
            get_static_word_embedding._cache[model_name] = api.load("word2vec-google-news-300")
        elif model_name == "fasttext":
            get_static_word_embedding._cache[model_name] = api.load("fasttext-wiki-news-subwords-300")
        elif model_name == "glove":
            get_static_word_embedding._cache[model_name] = torchtext.vocab.GloVe(name="6B", dim=100)
        else:
            raise ValueError("Model must be 'word2vec', 'fasttext', or 'glove'.")

    model = get_static_word_embedding._cache[model_name]

    if model_name in ["word2vec", "fasttext"]:
        if word in model:
            return model[word]
        else:
            return None
    elif model_name == "glove":
        if word in model.stoi:
            return model[word].numpy()
        else:
            return None


def filter_oov_rows(df, model_name="word2vec"):
    """
    Remove rows from the DataFrame where any of the word columns ('w1', 'w2')
    contains a word that is not in the embedding model's vocabulary.
    """
    def get_word_embedding(model_name="word2vec"):
        import gensim.downloader as api
        import torchtext

        if not hasattr(get_word_embedding, "_cache"):
            get_word_embedding._cache = {}

        if model_name not in get_word_embedding._cache:
            if model_name == "word2vec":
                get_word_embedding._cache[model_name] = api.load("word2vec-google-news-300")
            elif model_name == "fasttext":
                get_word_embedding._cache[model_name] = api.load("fasttext-wiki-news-subwords-300")
            elif model_name == "glove":
                get_word_embedding._cache[model_name] = torchtext.vocab.GloVe(name="6B", dim=100)
            else:
                raise ValueError("Model must be 'word2vec', 'fasttext', or 'glove'.")

        return get_word_embedding._cache[model_name]

    model = get_word_embedding(model_name=model_name)

    def is_oov(word):
        if model_name == "glove":
            return word not in model.stoi
        else:
            return word not in model

    def row_has_oov(row):
        return any(is_oov(row[col]) for col in ['w1', 'w2'])

    return df[~df.apply(row_has_oov, axis=1)].reset_index(drop=True)


def compute_or_load_word_embeddings(word, model_name="paraphrase-MiniLM-L6-v2"):
    """Embedding of a single word: the [CLS] state for roberta-base-emotion, the
    sentence-transformers embedding for the other transformer models, and the
    static vector for word2vec, fastText and GloVe; cached on disk."""

    static_models = ['word2vec', 'fasttext', 'glove']
    key = f"{model_name}::{word}"
    cache_file = f'{config.INTERIM_DATA_PATH}{model_name.replace("/", "_")}_embedding_cache.db'

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    if model_name not in static_models:
        with shelve.open(cache_file) as embedding_cache:
            if key in embedding_cache:
                return embedding_cache[key]

            if model_name == 'bhadresh-savani/roberta-base-emotion':
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModel.from_pretrained(model_name).to(device)
                model.eval()

                encoded = tokenizer(word, return_tensors="pt", truncation=True, padding=True).to(device)
                with torch.no_grad():
                    outputs = model(**encoded)
                    cls_embedding = outputs.last_hidden_state[:, 0, :]
                    embedding = cls_embedding.squeeze(0).cpu().numpy()
            else:
                try:
                    model = SentenceTransformer(model_name, device=device)
                    embedding = np.array(model.encode(word))
                except Exception:
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModel.from_pretrained(model_name).to(device)
                    model.eval()

                    encoded = tokenizer(word, return_tensors="pt", truncation=True, padding=True).to(device)
                    with torch.no_grad():
                        outputs = model(**encoded)
                        cls_embedding = outputs.last_hidden_state[:, 0, :]
                        embedding = cls_embedding.squeeze(0).cpu().numpy()

            embedding_cache[key] = embedding
            return embedding

    else:
        return get_static_word_embedding(word, model_name)


def filter_rows(df, min_count):
    """Rows whose largest count exceeds `min_count`."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return df[df[numeric_cols].max(axis=1) > min_count]


def find_top_levels_by_column(df, threshold=0.05):
    """
    Find level_0 and level_1 combinations that appear among the top values for each column.
    Top values are defined as the maximum value and any values within 'threshold' of the maximum.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The input dataframe with 'level_0' and 'level_1' as the first two columns
    threshold : float
        The maximum distance from the max value to be considered a top value
        
    Returns:
    --------
    pandas.DataFrame
        A dataframe with level_0, level_1, and the columns where they appear as top values
    """
    # Create a dictionary to store the results
    result_dict = {}
    
    # Process each column from the 3rd column onwards (skipping level_0 and level_1)
    for col in df.columns[2:]:
        # Find the maximum value for this column
        max_value = df[col].max()
        
        # Select indices where the value is within threshold of the max
        top_indices = df[df[col] >= (max_value - threshold)].index
        
        # For each top row, record the level_0 and level_1 combinations
        for idx in top_indices:
            level_0 = df.loc[idx, 'level_0']
            level_1 = df.loc[idx, 'level_1']
            
            # Create a unique key for this level_0, level_1 combination
            key = (level_0, level_1)
            
            # Add this column to the list of columns where this combination appears as top value
            if key not in result_dict:
                result_dict[key] = {
                    'level_0': level_0,
                    'level_1': level_1,
                    'flagged_columns': []
                }
            
            result_dict[key]['flagged_columns'].append(col)
    
    # Convert the dictionary to a dataframe
    result_df = pd.DataFrame([
        {
            'level_0': info['level_0'],
            'level_1': info['level_1'],
            'flagged_columns': ', '.join(map(str, info['flagged_columns']))
        }
        for info in result_dict.values()
    ])
    
    # If the result is empty, return an empty dataframe with the expected columns
    if result_df.empty:
        return pd.DataFrame(columns=['level_0', 'level_1', 'flagged_columns'])
    
    result_df['num_columns'] = result_df['flagged_columns'].apply(lambda x: len(x.split(', ')))
    result_df = result_df.sort_values('num_columns', ascending=False).drop('num_columns', axis=1)
    
    return result_df


def check_presence_in_wordnet(input_word):
    """Whether the lower-cased word is a WordNet noun lemma."""
    input_word = input_word.lower()
    all_lemmas = []
    for synset in wordnet.all_synsets('n'):
        for lemma in synset.lemmas():
            all_lemmas.append(lemma.name())
    return input_word in all_lemmas
