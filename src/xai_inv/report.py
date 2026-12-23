from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from xai_inv.data import LABELS
from xai_inv.explanations import timing_summary
from xai_inv.results import ALL_LABELS

RANKING_METRIC = "spearman"
REJECTION_REASONS = {
    "transformation_rejected": "Transformation rejected",
    "length_ratio_out_of_range": "Length ratio",
    "fact_preservation_failed": "Fact preservation",
    "relation_preservation_failed": "Negated relation preservation",
    "low_semantic_similarity": "SBERT",
    "low_nli_entailment": "NLI",
    "detector_decision_changed": "Decision changed",
}


def _number(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.3f}"


def _changed_words(original_text: str, transformed_text: str) -> tuple[int, int]:
    original_words = original_text.split()
    transformed_words = transformed_text.split()
    changed = sum(a != b for a, b in zip(original_words, transformed_words, strict=False))
    changed += abs(len(original_words) - len(transformed_words))
    return changed, len(original_words)


def _markdown_text(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _interval(mean: float, low: float, high: float) -> str:
    return "—" if pd.isna(mean) else f"{mean:.3f} [{low:.3f}, {high:.3f}]"


def rank_methods(results: pd.DataFrame, metric: str = RANKING_METRIC) -> pd.DataFrame:
    table = results[results.metric.eq(metric)]
    ranked = table.assign(rank=table.groupby("transformation")["mean"].rank(ascending=False))
    summary = (
        ranked.groupby("method")
        .agg(mean_rank=("rank", "mean"), mean=("mean", "mean"))
        .reset_index()
    )
    return summary.sort_values(["mean_rank", "mean"], ascending=[True, False], ignore_index=True)


def _ranking_lines(results: pd.DataFrame, min_gap: float) -> list[str]:
    transformations = sorted(results.transformation.unique())
    by_group = results[results.metric.eq(RANKING_METRIC)].set_index(["method", "transformation"])
    lines = [
        "",
        "## Ranking of XAI methods",
        "",
        f"Methods ranked by mean {RANKING_METRIC} within each transformation, "
        "rank averaged over transformations. Values: mean [bootstrap CI].",
        "",
        "| Rank | Method | Mean rank | " + " | ".join(transformations) + " |",
        "|---:|---|---:|" + "---:|" * len(transformations),
    ]
    for position, row in enumerate(rank_methods(results).itertuples(index=False), start=1):
        cells = []
        for transformation in transformations:
            if (row.method, transformation) in by_group.index:
                group = by_group.loc[(row.method, transformation)]
                cells.append(_interval(group["mean"], group.ci_low, group.ci_high))
            else:
                cells.append("—")
        lines.append(
            f"| {position} | {row.method} | {row.mean_rank:.2f} | " + " | ".join(cells) + " |"
        )

    lines += [
        "",
        "## Results with baselines",
        "",
        "Normalized = (mean - random) / (rerun - random). It is left empty when the rerun "
        f"baseline is less than {min_gap} above the random one.",
        "",
        "| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | "
        "Normalized [CI] |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in results.sort_values(["transformation", "method", "metric"]).itertuples():
        normalized = "—"
        if row.rerun - row.random >= min_gap:
            normalized = _interval(row.normalized, row.normalized_ci_low, row.normalized_ci_high)
        lines.append(
            f"| {row.transformation} | {row.method} | {row.metric} | {row.n_pairs} | "
            f"{_interval(row.mean, row.ci_low, row.ci_high)} | {_number(row.random)} | "
            f"{_number(row.rerun)} | {normalized} |"
        )
    return lines


def _label_lines(results: pd.DataFrame, min_gap: float) -> list[str]:
    by_label = results.set_index(["transformation", "method", "metric", "label"])
    lines = [
        "",
        "## Results by label",
        "",
        "Pairs with human and ChatGPT originals aggregated separately. Values: mean [bootstrap CI] "
        f"and normalized score (empty when the rerun baseline is less than {min_gap} above "
        "the random one).",
        "",
        "| Transformation | Method | Metric | Human pairs | Human mean [CI] | Human normalized | "
        "ChatGPT pairs | ChatGPT mean [CI] | ChatGPT normalized |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = results[results.label.eq(ALL_LABELS)].sort_values(
        ["transformation", "method", "metric"]
    )
    for group in groups.itertuples(index=False):
        cells = []
        for label in LABELS:
            row = by_label.loc[(group.transformation, group.method, group.metric, label)]
            normalized = row.normalized if row.rerun - row.random >= min_gap else float("nan")
            cells += [
                str(int(row.n_pairs)),
                _interval(row["mean"], row.ci_low, row.ci_high),
                _number(normalized),
            ]
        lines.append(
            f"| {group.transformation} | {group.method} | {group.metric} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def create_report(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    pairs_path = interim_dir / "filtered_pairs.parquet"
    metrics_path = interim_dir / "metrics.parquet"
    texts_path = interim_dir / "texts.parquet"
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Filtered pairs not found: {pairs_path}. Run 'filter' first.")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics not found: {metrics_path}. Run 'metrics' first.")
    if not texts_path.is_file():
        raise FileNotFoundError(f"Prepared texts not found: {texts_path}. Run 'prepare' first.")

    pairs = pd.read_parquet(pairs_path)
    metrics = pd.read_parquet(metrics_path)
    texts = pd.read_parquet(texts_path)
    required_pair_columns = {
        "pair_id",
        "text_id",
        "label",
        "transformation",
        "transformation_status",
        "filter_status",
        "filter_reason",
        "original_text",
        "transformed_text",
        "original_predicted_label",
        "transformed_predicted_label",
        "original_p_chatgpt",
        "transformed_p_chatgpt",
    }
    required_metric_columns = {
        "pair_id",
        "text_id",
        "transformation",
        "method",
        "alignment_coverage",
        "spearman",
        "top_k_jaccard",
    }
    required_text_columns = {"text_id", "source", "question"}
    missing_pairs = required_pair_columns - set(pairs.columns)
    missing_metrics = required_metric_columns - set(metrics.columns)
    missing_texts = required_text_columns - set(texts.columns)
    if missing_pairs:
        raise ValueError(
            f"Filtered pairs missing required columns: {', '.join(sorted(missing_pairs))}"
        )
    if missing_metrics:
        raise ValueError(f"Metrics missing required columns: {', '.join(sorted(missing_metrics))}")
    if missing_texts:
        raise ValueError(
            f"Prepared texts missing required columns: {', '.join(sorted(missing_texts))}"
        )

    total_pairs = len(pairs)
    transformed_pairs = int(pairs.transformation_status.eq("ok").sum())
    accepted_pairs = int(pairs.filter_status.eq("accepted").sum())
    detector_rejections = int(pairs.filter_reason.eq("detector_decision_changed").sum())
    valid_pairs = pairs[pairs.transformation_status.eq("ok")].copy()
    synonym_pairs = valid_pairs[valid_pairs.transformation.eq("synonyms")]
    word_changes = [
        _changed_words(row.original_text, row.transformed_text)
        for row in synonym_pairs.itertuples(index=False)
    ]
    changed_words = sum(change[0] for change in word_changes)
    total_words = sum(change[1] for change in word_changes)
    replacement_rates = [changed / total for changed, total in word_changes if total > 0]
    changed_word_rate = changed_words / total_words if total_words else float("nan")
    median_replacement_rate = pd.Series(replacement_rates).median()
    confidence_changes = (
        pd.to_numeric(valid_pairs.original_p_chatgpt, errors="coerce")
        - pd.to_numeric(valid_pairs.transformed_p_chatgpt, errors="coerce")
    ).abs()

    original_labels = pd.to_numeric(valid_pairs.original_predicted_label, errors="coerce")
    transformed_labels = pd.to_numeric(valid_pairs.transformed_predicted_label, errors="coerce")
    metrics_with_confidence = metrics.merge(
        valid_pairs[["pair_id", "original_p_chatgpt", "transformed_p_chatgpt"]],
        on="pair_id",
        how="left",
    ).merge(texts[["text_id", "source", "question"]], on="text_id", how="left")
    metrics_with_confidence["abs_p_chatgpt_change"] = (
        metrics_with_confidence.original_p_chatgpt - metrics_with_confidence.transformed_p_chatgpt
    ).abs()

    lines = [
        f"# Experiment report: {cfg.name}",
        "",
        "## Pair filtering",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| Input pairs | {total_pairs} |",
        f"| Valid transformations | {transformed_pairs} |",
        f"| Accepted pairs | {accepted_pairs} |",
        f"| Rejected after detector decision change | {detector_rejections} |",
        "",
        "| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | "
        + " | ".join(REJECTION_REASONS.values())
        + " |",
        "|---|" + "---:|" * (4 + len(REJECTION_REASONS)),
    ]
    for transformation, group in pairs.groupby("transformation", sort=True):
        accepted = group[group.filter_status.eq("accepted")]
        rejections = " | ".join(
            str(int(group.filter_reason.eq(reason).sum())) for reason in REJECTION_REASONS
        )
        lines.append(
            f"| {transformation} | {len(group)} | {len(accepted)} | "
            f"{int(accepted.label.eq(0).sum())} | {int(accepted.label.eq(1).sum())} | "
            f"{rejections} |"
        )

    lines += [
        "",
        "## Transformation impact",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| Changed words (synonyms) | {changed_words} / {total_words} |",
        f"| Changed-word rate | {_number(changed_word_rate)} |",
        f"| Median pair-level changed-word rate | {_number(median_replacement_rate)} |",
        f"| Mean absolute change in p_chatgpt | {_number(confidence_changes.mean())} |",
        f"| Median absolute change in p_chatgpt | {_number(confidence_changes.median())} |",
        f"| Maximum absolute change in p_chatgpt | {_number(confidence_changes.max())} |",
        "",
        "## Detector decisions",
        "",
        "| Text version | Human (0) | ChatGPT (1) |",
        "|---|---:|---:|",
        f"| Original | {int((original_labels == 0).sum())} | {int((original_labels == 1).sum())} |",
        f"| Transformed | {int((transformed_labels == 0).sum())} | "
        f"{int((transformed_labels == 1).sum())} |",
        "",
        "## Invariance metrics",
        "",
        "| Transformation | Method | Pairs | Alignment coverage | Spearman mean | "
        "Spearman median | Top-k Jaccard mean | Top-k Jaccard median |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if metrics.empty:
        lines.append("| — | — | 0 | — | — | — | — | — |")
    else:
        for (transformation, method), group in metrics.groupby(
            ["transformation", "method"], sort=True
        ):
            lines.append(
                f"| {transformation} | {method} | {len(group)} | "
                f"{_number(group.alignment_coverage.mean())} | {_number(group.spearman.mean())} | "
                f"{_number(group.spearman.median())} | {_number(group.top_k_jaccard.mean())} | "
                f"{_number(group.top_k_jaccard.median())} |"
            )

    results_path = interim_dir / "results.parquet"
    if results_path.is_file():
        results = pd.read_parquet(results_path)
        min_gap = float(cfg.metrics.min_baseline_gap)
        lines += _ranking_lines(results[results.label.eq(ALL_LABELS)], min_gap)
        lines += _label_lines(results, min_gap)

    explanations_path = interim_dir / "explanations.parquet"
    if explanations_path.is_file():
        timing = timing_summary(pd.read_parquet(explanations_path))
        lines += [
            "",
            "## Explanation time",
            "",
            "| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in timing.itertuples(index=False):
            lines.append(
                f"| {row.method} | {row.device} | {row.count} | {_number(row.mean)} | "
                f"{_number(row.median)} | {_number(row.sum)} |"
            )

    lines.extend(
        [
            "",
            "## Least stable explanation pairs",
            "",
            "| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |",
            "|---|---|---:|---:|---:|",
        ]
    )
    if metrics_with_confidence.empty:
        lines.append("| — | — | — | — | — |")
    else:
        least_stable = metrics_with_confidence.nsmallest(3, "spearman")
        for row in least_stable.itertuples(index=False):
            lines.append(
                f"| {row.pair_id} | {row.method} | {_number(row.spearman)} | "
                f"{_number(row.top_k_jaccard)} | {_number(row.abs_p_chatgpt_change)} |"
            )
        for row in least_stable.drop_duplicates("pair_id").itertuples(index=False):
            lines.extend(
                [
                    "",
                    f"### {row.pair_id}",
                    "",
                    f"**Source:** {_markdown_text(row.source)}  ",
                    f"**Question:** {_markdown_text(row.question)}",
                ]
            )

    out_path = interim_dir / "report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
