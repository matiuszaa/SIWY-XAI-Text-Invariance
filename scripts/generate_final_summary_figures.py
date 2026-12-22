"""Build cross-run figures for the final project report."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "v1 (preliminary)": ROOT / "data/interim/full-xai-invariance",
    "v2 (final protocol)": ROOT / "data/interim/full-xai-invariance-v2",
    "v3.1 (paraphrase)": ROOT / "data/interim/full-xai-invariance-v3.1",
}
OUTPUT = ROOT / "data/interim/final-summary/figures"
TRANSFORMATIONS = ["synonyms", "backtranslation", "paraphrase"]
METHODS = ["ig", "shap", "lime"]
METHOD_LABELS = {"ig": "IG", "shap": "SHAP", "lime": "LIME"}
COLORS = {"ig": "#1f77b4", "shap": "#2ca02c", "lime": "#d62728"}


def save(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
    plt.close(figure)


def acceptance_table() -> pd.DataFrame:
    rows = []
    for version, directory in RUNS.items():
        pairs = pd.read_parquet(directory / "filtered_pairs.parquet")
        for transformation, group in pairs.groupby("transformation", sort=False):
            rows.append(
                {
                    "version": version,
                    "transformation": transformation,
                    "accepted": int(group.filter_status.eq("accepted").sum()),
                    "total": len(group),
                }
            )
    return pd.DataFrame(rows).assign(rate=lambda table: table.accepted / table.total)


def plot_acceptance(table: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(len(TRANSFORMATIONS))
    width = 0.24
    versions = list(RUNS)
    for index, version in enumerate(versions):
        values, labels = [], []
        for transformation in TRANSFORMATIONS:
            row = table[(table.version == version) & (table.transformation == transformation)]
            values.append(row.rate.iloc[0] if not row.empty else np.nan)
            label = "—"
            if not row.empty:
                accepted = int(row.accepted.iloc[0])
                total = int(row.total.iloc[0])
                label = f"{accepted}/{total}"
            labels.append(label)
        bars = axis.bar(positions + (index - 1) * width, values, width, label=version)
        for bar, label, value in zip(bars, labels, values, strict=True):
            if not np.isnan(value):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.025,
                    label,
                    ha="center",
                    fontsize=8,
                )
    axis.set_xticks(positions, ["Synonyms", "Back-translation", "Paraphrase"])
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("Accepted-pair rate")
    axis.set_title("Accepted transformations by protocol version")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    save(figure, "accepted_pair_rates_by_version.png")


def plot_spearman() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for axis, transformation in zip(axes, TRANSFORMATIONS, strict=True):
        available = []
        for index, (_version, directory) in enumerate(RUNS.items()):
            results = pd.read_parquet(directory / "results.parquet")
            if (results.transformation == transformation).any():
                available.append(index)
        for method in METHODS:
            x_values, means, lower, upper = [], [], [], []
            for index, (_version, directory) in enumerate(RUNS.items()):
                results = pd.read_parquet(directory / "results.parquet")
                row = results[
                    (results.transformation == transformation)
                    & (results.label == "all")
                    & (results.method == method)
                    & (results.metric == "spearman")
                ]
                if row.empty:
                    continue
                x_values.append(index)
                mean = row["mean"].iloc[0]
                means.append(mean)
                lower.append(mean - row.ci_low.iloc[0])
                upper.append(row.ci_high.iloc[0] - mean)
            axis.errorbar(
                x_values,
                means,
                yerr=np.vstack([lower, upper]),
                marker="o",
                capsize=3,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
        run_labels = ["v1*", "v2", "v3.1"]
        axis.set_xticks(available, [run_labels[index] for index in available])
        axis.set_title(transformation.replace("-", " ").title())
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("Mean Spearman correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        title="Method",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
    )
    figure.suptitle("Explanation stability across protocol versions (v1 is preliminary)", y=1.03)
    save(figure, "spearman_across_versions.png")


def plot_v31_filter_outcomes() -> None:
    pairs = pd.read_parquet(RUNS["v3.1 (paraphrase)"] / "filtered_pairs.parquet")
    counts = pairs.filter_reason.value_counts().rename_axis("reason").reset_index(name="count")
    labels = {
        "passed": "Accepted",
        "fact_preservation_failed": "Fact preservation",
        "relation_preservation_failed": "Negated relation",
        "low_nli_entailment": "Low NLI",
        "low_semantic_similarity": "Low SBERT",
        "length_ratio_out_of_range": "Length ratio",
        "detector_decision_changed": "Detector decision",
    }
    counts["label"] = counts.reason.map(labels).fillna(counts.reason)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    bars = axis.barh(counts.label, counts["count"], color="#4c78a8")
    for bar, count in zip(bars, counts["count"], strict=True):
        axis.text(count + 1, bar.get_y() + bar.get_height() / 2, str(count), va="center")
    axis.set_xlim(0, max(counts["count"]) * 1.15)
    axis.set_xlabel("Pairs")
    axis.set_title("Full v3.1 paraphrase filtering outcomes (n=200)")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    save(figure, "v3_1_filter_outcomes.png")


def plot_recommended_final_result() -> None:
    """Plot the declared final evidence: v2 for two transformations, v3.1 for paraphrase."""
    sources = {
        "synonyms": RUNS["v2 (final protocol)"],
        "backtranslation": RUNS["v2 (final protocol)"],
        "paraphrase": RUNS["v3.1 (paraphrase)"],
    }
    positions = np.arange(len(TRANSFORMATIONS))
    width = 0.24
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for method_index, method in enumerate(METHODS):
        means, lower, upper = [], [], []
        for transformation in TRANSFORMATIONS:
            results = pd.read_parquet(sources[transformation] / "results.parquet")
            row = results[
                (results.transformation == transformation)
                & (results.label == "all")
                & (results.method == method)
                & (results.metric == "spearman")
            ].iloc[0]
            means.append(row["mean"])
            lower.append(row["mean"] - row["ci_low"])
            upper.append(row["ci_high"] - row["mean"])
        axis.bar(
            positions + (method_index - 1) * width,
            means,
            width,
            label=METHOD_LABELS[method],
            color=COLORS[method],
            yerr=np.vstack([lower, upper]),
            capsize=3,
        )
    axis.set_xticks(
        positions,
        ["Synonyms\n(v2)", "Back-translation\n(v2)", "Paraphrase\n(v3.1)"],
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean Spearman correlation")
    axis.set_title("Recommended final result: explanation stability")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Method")
    save(figure, "final_recommended_spearman.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = acceptance_table()
    table.to_csv(OUTPUT.parent / "accepted_pair_rates.csv", index=False)
    plot_acceptance(table)
    plot_spearman()
    plot_v31_filter_outcomes()
    plot_recommended_final_result()


if __name__ == "__main__":
    main()
