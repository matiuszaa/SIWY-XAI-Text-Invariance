from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from omegaconf import DictConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["ig", "shap", "lime"]
METHOD_LABELS = {"ig": "IG", "shap": "SHAP", "lime": "LIME"}
COLORS = {"ig": "#1f77b4", "shap": "#2ca02c", "lime": "#d62728"}
LABELS = ["human", "chatgpt"]
LABEL_NAMES = {"human": "Human", "chatgpt": "ChatGPT"}


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _aggregate_metric(results: pd.DataFrame, metric: str, path: Path) -> None:
    table = results[(results.label.eq("all")) & (results.metric.eq(metric))]
    transformations = sorted(table.transformation.unique())
    positions = np.arange(len(transformations))
    width = 0.24
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for index, method in enumerate(METHODS):
        rows = table[table.method.eq(method)].set_index("transformation").reindex(transformations)
        values = rows["mean"].to_numpy()
        lower = values - rows["ci_low"].to_numpy()
        upper = rows["ci_high"].to_numpy() - values
        axis.bar(
            positions + (index - 1) * width,
            values,
            width,
            label=METHOD_LABELS[method],
            color=COLORS[method],
            yerr=np.vstack([lower, upper]),
            capsize=3,
        )
    axis.set_xticks(positions, transformations)
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.set_ylim(0, 1)
    axis.set_title(f"{metric.replace('_', ' ').title()} by transformation")
    axis.legend(title="Method")
    axis.grid(axis="y", alpha=0.25)
    _save(figure, path)


def _confidence_scatter(metrics: pd.DataFrame, pairs: pd.DataFrame, path: Path) -> None:
    confidence = pairs.loc[
        pairs.filter_status.eq("accepted"),
        ["pair_id", "transformation", "original_p_chatgpt", "transformed_p_chatgpt"],
    ].copy()
    confidence["abs_confidence_change"] = (
        confidence.original_p_chatgpt - confidence.transformed_p_chatgpt
    ).abs()
    table = metrics.merge(
        confidence[["pair_id", "abs_confidence_change"]], on="pair_id", how="inner"
    )
    transformations = sorted(table.transformation.unique())
    figure, axes = plt.subplots(1, len(transformations), figsize=(4.5 * len(transformations), 4.2))
    axes = np.atleast_1d(axes)
    for axis, transformation in zip(axes, transformations, strict=True):
        group = table[table.transformation.eq(transformation)]
        for method in METHODS:
            rows = group[group.method.eq(method)]
            axis.scatter(
                rows.abs_confidence_change,
                rows.spearman,
                alpha=0.55,
                s=18,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
        axis.set_title(transformation)
        axis.set_xlabel("Absolute change in detector confidence")
        axis.set_ylim(-1, 1)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Spearman correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, title="Method", loc="upper center", ncol=len(METHODS))
    figure.suptitle("Explanation stability vs detector-confidence change", y=1.04)
    _save(figure, path)


def _by_label(results: pd.DataFrame, path: Path) -> None:
    table = results[(results.metric.eq("spearman")) & (results.label.isin(LABELS))]
    transformations = sorted(table.transformation.unique())
    figure, axes = plt.subplots(1, len(transformations), figsize=(4.2 * len(transformations), 4.4))
    axes = np.atleast_1d(axes)
    positions = np.arange(len(METHODS))
    width = 0.34
    for axis, transformation in zip(axes, transformations, strict=True):
        group = table[table.transformation.eq(transformation)]
        for index, label in enumerate(LABELS):
            rows = group[group.label.eq(label)].set_index("method").reindex(METHODS)
            values = rows["mean"].to_numpy()
            lower = values - rows["ci_low"].to_numpy()
            upper = rows["ci_high"].to_numpy() - values
            bars = axis.bar(
                positions + (index - 0.5) * width,
                values,
                width,
                label=LABEL_NAMES[label],
                yerr=np.vstack([lower, upper]),
                capsize=3,
            )
            for bar, count in zip(bars, rows.n_pairs, strict=True):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.02,
                    f"n={int(count)}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=8,
                )
        axis.set_title(transformation)
        axis.set_xticks(positions, [METHOD_LABELS[method] for method in METHODS])
        axis.set_ylim(-0.15, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Spearman correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, title="Original label", loc="upper center", ncol=2)
    figure.suptitle("Stability by original label (numbers show accepted pairs)", y=1.04)
    _save(figure, path)


def create_plots(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    results_path = interim_dir / "results.parquet"
    metrics_path = interim_dir / "metrics.parquet"
    pairs_path = interim_dir / "filtered_pairs.parquet"
    for path in (results_path, metrics_path, pairs_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required plot input not found: {path}")

    figures_dir = interim_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    results = pd.read_parquet(results_path)
    metrics = pd.read_parquet(metrics_path)
    pairs = pd.read_parquet(pairs_path)
    _aggregate_metric(results, "spearman", figures_dir / "spearman_by_transformation.png")
    _aggregate_metric(results, "top_k_jaccard", figures_dir / "top_k_jaccard_by_transformation.png")
    _confidence_scatter(metrics, pairs, figures_dir / "spearman_vs_confidence_change.png")
    _by_label(results, figures_dir / "spearman_by_label.png")
    return figures_dir
