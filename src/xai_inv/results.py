from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from xai_inv.data import LABELS, text_key
from xai_inv.metrics import SIMILARITY_NAMES

ALL_LABELS = "all"
RESULT_COLUMNS = [
    "transformation",
    "label",
    "method",
    "metric",
    "n_pairs",
    "mean",
    "ci_low",
    "ci_high",
    "random",
    "rerun",
    "normalized",
    "normalized_ci_low",
    "normalized_ci_high",
]


def normalize(value, random, rerun):
    value, random, rerun = (np.asarray(x, dtype=float) for x in (value, random, rerun))
    gap = rerun - random
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gap > 0, (value - random) / gap, np.nan)


def bootstrap_group(
    values: np.ndarray,
    random: np.ndarray,
    rerun: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return dict.fromkeys(RESULT_COLUMNS[5:], np.nan) | {"n_pairs": 0}
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = values[idx].mean(axis=1)
    normalized = normalize(means, random[idx].mean(axis=1), rerun[idx].mean(axis=1))
    tail = (1 - confidence) / 2 * 100
    with np.errstate(invalid="ignore"):
        norm_low, norm_high = np.nanpercentile(normalized, [tail, 100 - tail])
    return {
        "n_pairs": n,
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(means, tail)),
        "ci_high": float(np.percentile(means, 100 - tail)),
        "random": float(random.mean()),
        "rerun": float(rerun.mean()),
        "normalized": float(normalize(values.mean(), random.mean(), rerun.mean())),
        "normalized_ci_low": float(norm_low),
        "normalized_ci_high": float(norm_high),
    }


def aggregate_results(
    metrics: pd.DataFrame, n_bootstrap: int, confidence: float, seed: int
) -> pd.DataFrame:
    if not 0 < confidence < 1:
        raise ValueError(f"metrics.confidence must be in (0, 1), got {confidence}")
    rows = []
    for (transformation, method), group in metrics.groupby(["transformation", "method"]):
        for label in [ALL_LABELS, *LABELS]:
            subset = group if label == ALL_LABELS else group[group.label.eq(LABELS[label])]
            for metric in SIMILARITY_NAMES:
                rerun = subset[f"{metric}_rerun"]
                if rerun.isna().all():
                    rerun = pd.Series(1.0, index=subset.index)
                valid = subset[metric].notna() & subset[f"{metric}_random"].notna() & rerun.notna()
                key = f"{transformation}:{method}:{metric}"
                if label != ALL_LABELS:
                    key += f":{label}"
                stats = bootstrap_group(
                    subset.loc[valid, metric].to_numpy(dtype=float),
                    subset.loc[valid, f"{metric}_random"].to_numpy(dtype=float),
                    rerun[valid].to_numpy(dtype=float),
                    n_bootstrap,
                    confidence,
                    np.random.default_rng([seed, int(text_key(key), 16)]),
                )
                rows.append(
                    {
                        "transformation": transformation,
                        "label": label,
                        "method": method,
                        "metric": metric,
                        **stats,
                    }
                )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def write_results(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    metrics_path = interim_dir / "metrics.parquet"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics not found: {metrics_path}. Run 'metrics' first.")
    results = aggregate_results(
        pd.read_parquet(metrics_path),
        n_bootstrap=int(cfg.metrics.n_bootstrap),
        confidence=float(cfg.metrics.confidence),
        seed=int(cfg.seed),
    )
    out_path = interim_dir / "results.parquet"
    results.to_parquet(out_path, index=False)
    return out_path
