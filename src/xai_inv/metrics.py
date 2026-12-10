from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.stats import spearmanr

from xai_inv.alignment import WordAligner, alignment_coverage
from xai_inv.data import text_key

METRIC_COLUMNS = [
    "pair_id",
    "text_id",
    "label",
    "transformation",
    "method",
    "word_alignment",
    "alignment_coverage",
    "n_aligned_words",
    "spearman",
    "top_k",
    "top_k_jaccard",
    "cosine",
    "spearman_random",
    "top_k_jaccard_random",
    "cosine_random",
    "spearman_rerun",
    "top_k_jaccard_rerun",
    "cosine_rerun",
]
SIMILARITY_NAMES = ["spearman", "top_k_jaccard", "cosine"]


def as_targets(word_alignment) -> list[list[int]]:
    return [[int(t) for t in np.atleast_1d(targets)] for targets in word_alignment]


def align_attributions(
    original_scores: list[float] | np.ndarray,
    transformed_scores: list[float] | np.ndarray,
    word_alignment: list[list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    original = np.asarray(original_scores, dtype=float)
    transformed = np.asarray(transformed_scores, dtype=float)
    if original.ndim != transformed.ndim or original.ndim != 1:
        raise ValueError("Attribution scores must be one-dimensional")
    if len(original) != len(word_alignment):
        raise ValueError("Word alignment must contain one entry for every original word")
    aligned = [i for i, targets in enumerate(word_alignment) if len(targets) > 0]
    for i in aligned:
        if min(word_alignment[i]) < 0 or max(word_alignment[i]) >= len(transformed):
            raise ValueError("Word alignment contains an out-of-range transformed-word index")
    summed = [transformed[list(word_alignment[i])].sum() for i in aligned]
    return original[aligned], np.asarray(summed, dtype=float)


def spearman_similarity(original: np.ndarray, transformed: np.ndarray) -> float:
    if len(original) < 2 or np.ptp(original) == 0 or np.ptp(transformed) == 0:
        return float("nan")
    return float(spearmanr(original, transformed).statistic)


def cosine_similarity(original: np.ndarray, transformed: np.ndarray) -> float:
    norm = np.linalg.norm(original) * np.linalg.norm(transformed)
    if len(original) == 0 or norm == 0:
        return float("nan")
    return float(np.dot(original, transformed) / norm)


def top_k_jaccard(
    original: np.ndarray, transformed: np.ndarray, fraction: float
) -> tuple[int, float]:
    if not 0 < fraction <= 1:
        raise ValueError(f"metrics.top_k_fraction must be in (0, 1], got {fraction}")
    if len(original) != len(transformed):
        raise ValueError("Top-k Jaccard requires equally sized aligned attribution vectors")
    if len(original) == 0:
        return 0, float("nan")

    k = min(len(original), max(1, ceil(len(original) * fraction)))
    original_top = set(np.argsort(-np.abs(original), kind="stable")[:k])
    transformed_top = set(np.argsort(-np.abs(transformed), kind="stable")[:k])
    return k, len(original_top & transformed_top) / len(original_top | transformed_top)


def similarities(original: np.ndarray, transformed: np.ndarray, fraction: float) -> dict:
    return {
        "spearman": spearman_similarity(original, transformed),
        "top_k_jaccard": top_k_jaccard(original, transformed, fraction)[1],
        "cosine": cosine_similarity(original, transformed),
    }


def random_baseline(
    original: np.ndarray,
    transformed: np.ndarray,
    fraction: float,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    draws = pd.DataFrame(
        [
            similarities(original, rng.permutation(transformed), fraction)
            for _ in range(n_permutations)
        ],
        columns=SIMILARITY_NAMES,
        dtype=float,
    )
    return {name: float(draws[name].mean()) for name in SIMILARITY_NAMES}


def rerun_baseline(
    main_scores, rerun_scores, word_alignment: list[list[int]], fraction: float
) -> dict[str, float]:
    if rerun_scores is None:
        return {name: float("nan") for name in SIMILARITY_NAMES}
    if len(rerun_scores) != len(main_scores):
        raise ValueError("Rerun explanation has a different number of words")
    same_words = [[i] if targets else [] for i, targets in enumerate(word_alignment)]
    main, rerun = align_attributions(main_scores, rerun_scores, same_words)
    return similarities(main, rerun, fraction)


def compute_metrics(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    pairs_path = interim_dir / "filtered_pairs.parquet"
    explanations_path = interim_dir / "explanations.parquet"
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Filtered pairs not found: {pairs_path}. Run 'filter' first.")
    if not explanations_path.is_file():
        raise FileNotFoundError(
            f"Explanations not found: {explanations_path}. Run 'explain' first."
        )

    pairs = pd.read_parquet(pairs_path)
    explanations = pd.read_parquet(explanations_path)
    required_pair_columns = {
        "pair_id",
        "text_id",
        "label",
        "transformation",
        "original_text",
        "transformed_text",
        "word_alignment",
        "filter_status",
    }
    required_explanation_columns = {"text_key", "method", "run", "scores"}
    missing_pairs = required_pair_columns - set(pairs.columns)
    missing_explanations = required_explanation_columns - set(explanations.columns)
    if missing_pairs:
        raise ValueError(
            f"Filtered pairs missing required columns: {', '.join(sorted(missing_pairs))}"
        )
    if missing_explanations:
        raise ValueError(
            f"Explanations missing required columns: {', '.join(sorted(missing_explanations))}"
        )

    fraction = float(cfg.metrics.top_k_fraction)
    n_random = int(cfg.metrics.n_random)
    main = explanations[explanations.run.eq("main")]
    methods = sorted(main.method.unique())
    scores = {(row.text_key, row.method): row.scores for row in main.itertuples(index=False)}
    reruns = {
        (row.text_key, row.method): row.scores
        for row in explanations[explanations.run.eq("rerun")].itertuples(index=False)
    }
    aligner = None
    rows = []
    for pair in pairs[pairs.filter_status.eq("accepted")].itertuples(index=False):
        if pair.word_alignment is None:
            if aligner is None:
                aligner = WordAligner(
                    cfg.alignment.model, method=cfg.alignment.method, device=cfg.alignment.device
                )
            word_alignment = aligner.align(pair.original_text, pair.transformed_text)
        else:
            word_alignment = as_targets(pair.word_alignment)

        keys = (text_key(pair.original_text), text_key(pair.transformed_text))
        for method in methods:
            missing = [key for key in keys if (key, method) not in scores]
            if missing:
                raise ValueError(f"Missing {method} explanation for {pair.pair_id}")
            original, transformed = align_attributions(
                scores[keys[0], method], scores[keys[1], method], word_alignment
            )
            rng = np.random.default_rng(
                [int(cfg.seed), int(text_key(f"{pair.pair_id}:{method}"), 16)]
            )
            baseline = random_baseline(original, transformed, fraction, n_random, rng)
            rerun = rerun_baseline(
                scores[keys[0], method], reruns.get((keys[0], method)), word_alignment, fraction
            )
            rows.append(
                {
                    "pair_id": pair.pair_id,
                    "text_id": pair.text_id,
                    "label": int(pair.label),
                    "transformation": pair.transformation,
                    "method": method,
                    "word_alignment": word_alignment,
                    "alignment_coverage": alignment_coverage(word_alignment),
                    "n_aligned_words": len(original),
                    "top_k": top_k_jaccard(original, transformed, fraction)[0],
                    **similarities(original, transformed, fraction),
                    **{f"{name}_random": value for name, value in baseline.items()},
                    **{f"{name}_rerun": value for name, value in rerun.items()},
                }
            )

    out_path = interim_dir / "metrics.parquet"
    pd.DataFrame(rows, columns=METRIC_COLUMNS).to_parquet(out_path, index=False)
    return out_path
