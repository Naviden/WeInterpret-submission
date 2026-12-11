"""Transformed spaces (SPINE, POLAR) as embedding models, own-label scores and
method-independent relation candidates.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings import models
from src.embeddings.base import ArrayModel
from src.embeddings import transformed


def _base(n_words=400, d=24, seed=0):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(n_words)]
    return ArrayModel.from_matrix(words, rng.normal(size=(n_words, d)), name="toy"), words


SPINE = {"hidden": 16, "epochs": 2, "batch_size": 64}


def test_parse_name():
    assert transformed.parse_name("spine:all-mpnet-base-v2") == ("spine", "all-mpnet-base-v2")
    assert transformed.parse_name("polar:x") == ("polar", "x")
    assert transformed.parse_name("all-mpnet-base-v2") is None
    with pytest.raises(ValueError):
        transformed.parse_name("pca:all-mpnet-base-v2")


def test_spine_space_has_hidden_units_and_keeps_oov_nan():
    base, words = _base()
    model = transformed.TransformedModel("spine", base, words, SPINE, cache=False)
    assert model.n_dims == 16 and model.name == "spine:toy"
    out = model.encode(["w1", "w2", "not-a-word"])
    assert out.shape == (3, 16)
    assert not np.isnan(out[:2]).any() and np.isnan(out[2]).all()
    assert (out[:2] >= 0).all() and (out[:2] <= 1).all()          # clamped activations
    assert model.describe()["n_fit_words"] == len(words)


def test_polar_space_uses_antonym_axes(monkeypatch):
    base, words = _base()
    pairs = [(f"w{i}", f"w{i + 1}") for i in range(0, 40, 2)]
    monkeypatch.setattr("src.baselines.polar.wordnet_antonym_pairs", lambda: pairs)
    model = transformed.TransformedModel("polar", base, words, {"n_axes": 8}, cache=False)
    assert model.n_dims == 8 and model.describe()["antonym_pairs"] == 20
    out = model.encode(["w3", "zzz"])
    assert out.shape == (2, 8) and not np.isnan(out[0]).any() and np.isnan(out[1]).all()


def test_fit_is_deterministic():
    base, words = _base()
    a = transformed.TransformedModel("spine", base, words, SPINE, cache=False).encode(words[:5])
    b = transformed.TransformedModel("spine", base, words, SPINE, cache=False).encode(words[:5])
    np.testing.assert_allclose(a, b)


def test_loader_builds_transformed_model(monkeypatch, tmp_path):
    base, words = _base()
    monkeypatch.setattr(transformed, "_cache_dir", lambda: str(tmp_path)); monkeypatch.setattr(transformed, "_encoding_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(models, "SentenceTransformerModel", lambda name, **kw: base)
    model = models.load("spine:toy", fit_vocabulary=words, spine=SPINE, polar={"n_axes": 3})
    assert isinstance(model, transformed.TransformedModel) and model.n_dims == 16
    with pytest.raises(ValueError):
        models.load("spine:toy")                                   # no fit vocabulary


def test_driver_passes_space_settings(monkeypatch, tmp_path):
    from experiments.relation_comparison import run as driver
    base, words = _base()
    monkeypatch.setattr(transformed, "_cache_dir", lambda: str(tmp_path)); monkeypatch.setattr(transformed, "_encoding_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(models, "SentenceTransformerModel", lambda name, **kw: base)
    model = driver.build_model("spine:toy", words[:50], 0, spaces={"fit_vocabulary": words, "spine": SPINE})
    assert model.n_dims == 16 and model.space_description["space"] == "spine"
    plain = driver.build_model("toy", words[:50], 0, spaces={"fit_vocabulary": words, "spine": SPINE})
    assert plain.n_dims == 24 and plain.space_description is None


# -- own labels and method-independent relations ------------------------------------------

from collections import Counter

from src.evaluation import own_labels as ol


def test_word_steps_follow_the_hypernym_chain():
    steps = ol.word_steps("dog")
    assert steps and all(len(s) == 2 and s == tuple(sorted(s)) for s in steps)
    assert ("canine", "carnivore") in steps
    assert ol.word_steps("no_such_word_xyz") == frozenset()


def test_top_words_lift_prefers_dimensions_whose_top_words_carry_the_relation():
    words = ["dog", "wolf", "fox", "cat", "lion", "tiger", "car", "truck", "bus", "chair", "table", "lamp"]
    relation = ("canine", "carnivore")
    canine = np.array([w in ("dog", "wolf", "fox") for w in words], dtype=float)
    rng = np.random.default_rng(0)
    matrix = np.column_stack([canine * 5 + rng.normal(0, 0.1, len(words)), rng.normal(size=len(words)),
                              rng.normal(size=len(words))])
    model = ArrayModel.from_matrix(words, matrix, name="toy")
    scores, info = ol.top_words_scores(model, words, [relation], 3, top_n=3, poles="top")
    assert int(np.argmax(scores[relation])) == 0
    assert info["zero_base"] == 0


def test_antonym_axes_score_by_their_pole_words():
    relation = ("canine", "carnivore")
    scores, info = ol.antonym_axis_scores([("chair", "table"), ("dog", "car"), ("wolf", "fox")], [relation], 3)
    assert np.round(scores[relation]).tolist() == [0, 1, 2]
    assert info["no_label_hit"] == 0


def test_tie_break_randomises_uninformative_relations_without_changing_real_scores():
    a = ol.tie_break(("x", "y"), 0, 50); b = ol.tie_break(("x", "y"), 1, 50)
    assert a.max() < 1e-8
    assert list(np.argsort(a)) != list(np.argsort(b))           # a different order per seed, not index order


def test_independent_candidates_ignore_methods_and_are_seed_ordered():
    counts = Counter({("a", "b"): 50, ("c", "d"): 40, ("e", "f"): 5})
    first = [r for r, _ in ol.independent_candidates(counts, seed=0, min_pairs=30)]
    again = [r for r, _ in ol.independent_candidates(counts, seed=0, min_pairs=30)]
    assert first == again and set(first) == {("a", "b"), ("c", "d")}


def test_orientation_free_scores_merge_both_orientations():
    import pandas as pd
    norm = pd.DataFrame({"level_0": ["a", "b"], "level_1": ["b", "a"], "1": [0.2, 0.5], "2": [0.7, 0.1]})
    rsca = ol.orientation_free_rsca(norm, [("a", "b")], 2)
    assert np.allclose(rsca[("a", "b")], [0.5, 0.7])
    freq = pd.DataFrame({"1": [2.0, 3.0], "2": [1.0, 4.0]}, index=pd.MultiIndex.from_tuples([("a", "b"), ("b", "a")]))
    assert np.allclose(ol.orientation_free_frequency(freq, [("a", "b")], 2)[("a", "b")], [5.0, 5.0])


def test_spaces_of_one_base_share_pair_covariates(monkeypatch, tmp_path):
    from experiments.relation_comparison import run as driver
    base, words = _base()
    monkeypatch.setattr(transformed, "_cache_dir", lambda: str(tmp_path)); monkeypatch.setattr(transformed, "_encoding_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(models, "SentenceTransformerModel", lambda name, **kw: base)
    spine = driver.build_model("spine:toy", words[:50], 0, spaces={"fit_vocabulary": words, "spine": SPINE})
    plain = driver.build_model("toy", words[:50], 0, spaces={"fit_vocabulary": words, "spine": SPINE})
    assert spine.pair_key == plain.pair_key == "toy"
    np.testing.assert_allclose(spine.covariate_model.encode(words[:5]), plain.encode(words[:5]))
