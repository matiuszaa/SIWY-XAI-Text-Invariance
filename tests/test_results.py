import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from xai_inv.results import aggregate_results, bootstrap_group, normalize, write_results


def make_metrics():
    rows = []
    for method, rerun in [("ig", np.nan), ("lime", 0.5)]:
        for i in range(20):
            row = {"transformation": "synonyms", "method": method, "label": int(i < 5)}
            for metric in ["spearman", "top_k_jaccard", "cosine"]:
                row[metric] = 0.6 + 0.01 * i
                row[f"{metric}_random"] = 0.0
                row[f"{metric}_rerun"] = rerun
            rows.append(row)
    return pd.DataFrame(rows)


def test_normalize_places_value_between_baselines():
    assert normalize(0.5, 0.0, 1.0) == 0.5
    assert normalize(0.2, 0.2, 0.8) == 0.0
    assert np.isnan(normalize(0.5, 0.6, 0.6))


def test_bootstrap_group_ci_contains_mean_and_is_seeded():
    values = np.linspace(0, 1, 30)
    args = (values, np.zeros(30), np.ones(30), 500, 0.95)
    a = bootstrap_group(*args, np.random.default_rng(1))
    b = bootstrap_group(*args, np.random.default_rng(1))

    assert a == b
    assert a["mean"] == pytest.approx(0.5)
    assert a["ci_low"] < a["mean"] < a["ci_high"]
    assert a["normalized"] == pytest.approx(0.5)


def test_bootstrap_group_handles_empty_group():
    result = bootstrap_group(np.array([]), np.array([]), np.array([]), 10, 0.95, None)
    assert result["n_pairs"] == 0
    assert np.isnan(result["mean"])


def test_aggregate_results_treats_missing_rerun_as_deterministic():
    results = aggregate_results(make_metrics(), n_bootstrap=200, confidence=0.95, seed=0)

    assert len(results) == 18
    spearman = results[results.metric.eq("spearman") & results.label.eq("all")].set_index("method")
    assert spearman.loc["ig", "rerun"] == 1.0
    assert spearman.loc["lime", "rerun"] == 0.5
    assert spearman.loc["ig", "normalized"] == pytest.approx(0.695)
    assert spearman.loc["lime", "normalized"] == pytest.approx(1.39)
    assert (spearman.n_pairs == 20).all()


def test_aggregate_results_splits_pairs_by_label():
    metrics = make_metrics()
    metrics = metrics[metrics.method.eq("ig")]
    results = aggregate_results(metrics, n_bootstrap=200, confidence=0.95, seed=0)

    spearman = results[results.metric.eq("spearman")].set_index("label")
    assert spearman.index.tolist() == ["all", "human", "chatgpt"]
    assert spearman.n_pairs.tolist() == [20, 15, 5]
    assert spearman.loc["chatgpt", "mean"] == pytest.approx(0.62)
    assert spearman.loc["human", "mean"] == pytest.approx(0.72)


def test_aggregate_results_keeps_empty_label_groups():
    metrics = make_metrics()
    results = aggregate_results(metrics[metrics.label.eq(0)], 50, 0.95, seed=0)

    chatgpt = results[results.label.eq("chatgpt")]
    assert len(chatgpt) == 6
    assert (chatgpt.n_pairs == 0).all()
    assert chatgpt["mean"].isna().all()


def test_aggregate_results_for_all_labels_does_not_depend_on_split():
    metrics = make_metrics()
    a = aggregate_results(metrics, 100, 0.95, seed=3)
    b = aggregate_results(metrics.assign(label=0), 100, 0.95, seed=3)
    pd.testing.assert_frame_equal(a[a.label.eq("all")], b[b.label.eq("all")])


def test_aggregate_results_rejects_invalid_confidence():
    with pytest.raises(ValueError, match="confidence"):
        aggregate_results(make_metrics(), n_bootstrap=10, confidence=95, seed=0)


def test_write_results(tmp_path):
    make_metrics().to_parquet(tmp_path / "metrics.parquet", index=False)
    cfg = OmegaConf.create(
        {
            "seed": 1,
            "paths": {"interim": str(tmp_path)},
            "metrics": {"n_bootstrap": 50, "confidence": 0.9},
        }
    )

    out_path = write_results(cfg)

    assert out_path == tmp_path / "results.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(out_path), pd.read_parquet(write_results(cfg)))
