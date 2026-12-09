import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from xai_inv.results import aggregate_results, bootstrap_group, normalize, write_results


def make_metrics():
    rows = []
    for method, rerun in [("ig", np.nan), ("lime", 0.5)]:
        for i in range(20):
            row = {"transformation": "synonyms", "method": method}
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

    assert len(results) == 6
    spearman = results[results.metric.eq("spearman")].set_index("method")
    assert spearman.loc["ig", "rerun"] == 1.0
    assert spearman.loc["lime", "rerun"] == 0.5
    assert spearman.loc["ig", "normalized"] == pytest.approx(0.695)
    assert spearman.loc["lime", "normalized"] == pytest.approx(1.39)
    assert (spearman.n_pairs == 20).all()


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
