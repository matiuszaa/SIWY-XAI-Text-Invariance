import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from xai_inv import metrics
from xai_inv.data import text_key
from xai_inv.metrics import (
    align_attributions,
    as_targets,
    compute_metrics,
    cosine_similarity,
    random_baseline,
    rerun_baseline,
    similarities,
    spearman_similarity,
    top_k_jaccard,
)


def test_as_targets_accepts_identity_and_simalign_mappings():
    assert as_targets(np.array([1, 0])) == [[1], [0]]
    assert as_targets([np.array([0, 2]), np.array([], dtype=int)]) == [[0, 2], []]


def test_align_attributions_uses_saved_word_mapping():
    original, transformed = align_attributions([1.0, 2.0], [20.0, 10.0], [[1], [0]])
    np.testing.assert_allclose(original, [1.0, 2.0])
    np.testing.assert_allclose(transformed, [10.0, 20.0])


def test_align_attributions_sums_targets_and_drops_unaligned_words():
    original, transformed = align_attributions([1.0, 2.0, 3.0], [0.5, 0.25, 4.0], [[0, 1], [], [2]])
    np.testing.assert_allclose(original, [1.0, 3.0])
    np.testing.assert_allclose(transformed, [0.75, 4.0])


def test_align_attributions_rejects_invalid_mapping():
    with pytest.raises(ValueError, match="out-of-range"):
        align_attributions([1.0], [2.0], [[1]])


def test_cosine_similarity():
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == 0.0
    assert cosine_similarity(np.array([1.0, 2.0]), np.array([-2.0, -4.0])) == pytest.approx(-1.0)
    assert np.isnan(cosine_similarity(np.zeros(2), np.array([1.0, 2.0])))
    assert np.isnan(cosine_similarity(np.array([]), np.array([])))


def test_random_baseline_is_seeded_and_near_chance():
    original = np.linspace(-1, 1, 200)
    transformed = original * 2
    a = random_baseline(original, transformed, 0.1, 50, np.random.default_rng(0))
    b = random_baseline(original, transformed, 0.1, 50, np.random.default_rng(0))

    assert a == b
    assert set(a) == {"spearman", "top_k_jaccard", "cosine"}
    assert abs(a["spearman"]) < 0.05
    assert abs(a["cosine"]) < 0.05
    assert a["top_k_jaccard"] < 0.15


def test_random_baseline_is_nan_for_too_short_vectors():
    result = random_baseline(np.array([1.0]), np.array([2.0]), 0.5, 5, np.random.default_rng(0))
    assert np.isnan(result["spearman"])


def test_rerun_baseline_uses_only_aligned_words():
    main = [0.1, 0.9, -0.2, 0.5]
    result = rerun_baseline(main, [0.1, -5.0, -0.2, 0.5], [[0], [], [3], [1]], fraction=0.5)
    assert result == pytest.approx({"spearman": 1.0, "top_k_jaccard": 1.0, "cosine": 1.0})


def test_rerun_baseline_is_nan_for_deterministic_explainers():
    result = rerun_baseline([0.1, 0.2], None, [[0], [1]], fraction=0.5)
    assert all(np.isnan(value) for value in result.values())


def test_rerun_baseline_rejects_different_words():
    with pytest.raises(ValueError, match="different number of words"):
        rerun_baseline([0.1, 0.2], [0.1], [[0], [1]], fraction=0.5)


@pytest.mark.filterwarnings("error")
def test_spearman_is_nan_for_constant_attributions():
    assert np.isnan(spearman_similarity(np.zeros(4), np.arange(4.0)))
    assert np.isnan(spearman_similarity(np.arange(4.0), np.ones(4)))


def test_identical_attributions_have_perfect_metrics():
    scores = np.array([0.1, -0.8, 0.3, 0.6])
    assert cosine_similarity(scores, scores) == pytest.approx(1.0)
    assert spearman_similarity(scores, scores) == 1.0
    k, jaccard = top_k_jaccard(scores, scores, fraction=0.5)
    assert (k, jaccard) == (2, 1.0)


def test_compute_metrics_aligns_pairs_without_saved_mapping(tmp_path, monkeypatch):
    pd.DataFrame(
        {
            "pair_id": ["accepted", "rejected", "unaligned"],
            "text_id": ["a", "b", "a"],
            "label": [0, 1, 0],
            "transformation": ["synonyms", "synonyms", "backtranslation"],
            "original_text": ["x y z", "x y", "x y z"],
            "transformed_text": ["x y w", "x w", "z x"],
            "word_alignment": [[0, 1, 2], [0, 1], None],
            "filter_status": ["accepted", "rejected", "accepted"],
        }
    ).to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    pd.DataFrame(
        {
            "text_key": [text_key(t) for t in ["x y z", "x y w", "z x", "x y z"]],
            "method": ["ig", "ig", "ig", "ig"],
            "run": ["main", "main", "main", "rerun"],
            "scores": [[0.1, 0.9, -0.2], [0.1, 0.9, -0.2], [-0.2, 0.1], [0.0, 0.0, 1.0]],
        }
    ).to_parquet(tmp_path / "explanations.parquet", index=False)
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "paths": {"interim": str(tmp_path)},
            "metrics": {"top_k_fraction": 0.5, "n_random": 10},
            "alignment": {"model": "mbert", "method": "itermax", "device": "cpu"},
        }
    )

    class FakeAligner:
        def __init__(self, model, method, device):
            assert (model, method, device) == ("mbert", "itermax", "cpu")

        def align(self, original, transformed):
            assert (original, transformed) == ("x y z", "z x")
            return [[1], [], [0]]

    monkeypatch.setattr(metrics, "WordAligner", FakeAligner)

    out_path = compute_metrics(cfg)
    result = pd.read_parquet(out_path)

    assert out_path == tmp_path / "metrics.parquet"
    assert result.pair_id.tolist() == ["accepted", "unaligned"]
    assert result.method.tolist() == ["ig", "ig"]
    assert result.label.tolist() == [0, 0]
    assert [[t.tolist() for t in a] for a in result.word_alignment] == [
        [[0], [1], [2]],
        [[1], [], [0]],
    ]
    np.testing.assert_allclose(result.alignment_coverage, [1.0, 2 / 3])
    assert result.n_aligned_words.tolist() == [3, 2]
    np.testing.assert_allclose(result.spearman, [1.0, 1.0])
    assert result.top_k.tolist() == [2, 1]
    assert result.top_k_jaccard.tolist() == [1.0, 1.0]
    np.testing.assert_allclose(result.cosine, [1.0, 1.0])
    assert (result.spearman_random < 1.0).all()
    expected = spearman_similarity(np.array([0.1, 0.9, -0.2]), np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(result.spearman_rerun, [expected, -1.0])
    assert (
        result.spearman_random.iloc[0] == pd.read_parquet(compute_metrics(cfg)).spearman_random[0]
    )


def test_identical_texts_give_perfect_scores_through_pipeline(tmp_path):
    text = "a b c d e f"
    scores = [0.3, -0.1, 0.8, 0.0, -0.5, 0.2]
    pd.DataFrame(
        {
            "pair_id": ["same"],
            "text_id": ["t"],
            "label": [1],
            "transformation": ["synonyms"],
            "original_text": [text],
            "transformed_text": [text],
            "word_alignment": [list(range(6))],
            "filter_status": ["accepted"],
        }
    ).to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    pd.DataFrame(
        {"text_key": [text_key(text)], "method": ["ig"], "run": ["main"], "scores": [scores]}
    ).to_parquet(tmp_path / "explanations.parquet", index=False)
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "paths": {"interim": str(tmp_path)},
            "metrics": {"top_k_fraction": 0.5, "n_random": 20},
        }
    )

    row = pd.read_parquet(compute_metrics(cfg)).iloc[0]

    assert row.spearman == pytest.approx(1.0)
    assert row.top_k_jaccard == 1.0
    assert row.cosine == pytest.approx(1.0)
    assert row.alignment_coverage == 1.0
    assert row.spearman_random < row.spearman


def test_metrics_are_scale_invariant():
    scores = np.array([0.3, -0.1, 0.8, 0.05, -0.5])
    result = similarities(scores, 3 * scores, fraction=0.4)
    assert result == pytest.approx({"spearman": 1.0, "top_k_jaccard": 1.0, "cosine": 1.0})


def test_sign_flip_reverses_correlations_but_keeps_top_k():
    scores = np.array([0.3, -0.1, 0.8, 0.05, -0.5])
    result = similarities(scores, -scores, fraction=0.4)
    assert result == pytest.approx({"spearman": -1.0, "top_k_jaccard": 1.0, "cosine": -1.0})


def test_fully_unaligned_pair_gives_nan_metrics():
    original, transformed = align_attributions([1.0, 2.0], [3.0], [[], []])
    assert len(original) == len(transformed) == 0
    assert all(np.isnan(value) for value in similarities(original, transformed, 0.1).values())


def test_two_original_words_can_share_a_target():
    original, transformed = align_attributions([1.0, 2.0], [5.0], [[0], [0]])
    np.testing.assert_allclose(transformed, [5.0, 5.0])


def test_top_k_uses_at_least_one_word_and_breaks_ties_by_position():
    assert top_k_jaccard(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]), 0.01) == (1, 0.0)
    ties = np.ones(4)
    assert top_k_jaccard(ties, ties, 0.5) == (2, 1.0)
