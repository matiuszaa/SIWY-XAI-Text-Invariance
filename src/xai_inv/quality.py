from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from xai_inv.detector import Detector
from xai_inv.transforms import split_sentences

FILTER_COLUMNS = [
    "original_predicted_label",
    "transformed_predicted_label",
    "original_p_chatgpt",
    "transformed_p_chatgpt",
    "length_ratio",
    "semantic_similarity",
    "nli_entailment",
    "filter_status",
    "filter_reason",
]


def length_ratio(original: str, transformed: str) -> float:
    return len(transformed.split()) / len(original.split())


def semantic_similarity(
    originals: list[str], transformed: list[str], model_name: str, device: str
) -> np.ndarray:
    model = SentenceTransformer(model_name, device=device)
    a = model.encode(originals, convert_to_tensor=True, normalize_embeddings=True)
    b = model.encode(transformed, convert_to_tensor=True, normalize_embeddings=True)
    return (a * b).sum(dim=-1).cpu().numpy()


class NliModel:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        labels = {name.lower(): index for index, name in self.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError(f"NLI model has no entailment label: {self.model.config.id2label}")
        self.entailment = labels["entailment"]

    @torch.inference_mode()
    def __call__(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        probs = []
        for start in range(0, len(premises), self.batch_size):
            batch = self.tokenizer(
                premises[start : start + self.batch_size],
                hypotheses[start : start + self.batch_size],
                padding=True,
                truncation="only_first",
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**batch).logits
            probs.append(logits.softmax(-1)[:, self.entailment].float().cpu().numpy())
        return np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)


def nli_entailment(
    originals: list[str],
    transformed: list[str],
    entail: Callable[[list[str], list[str]], np.ndarray],
) -> np.ndarray:
    premises, hypotheses, owners = [], [], []
    for index, pair in enumerate(zip(originals, transformed, strict=True)):
        for premise, text in (pair[::-1], pair):
            for sentence in (s for paragraph in split_sentences(text) for s in paragraph):
                premises.append(premise)
                hypotheses.append(sentence)
                owners.append(index)
    scores = np.ones(len(originals))
    np.minimum.at(scores, owners, entail(premises, hypotheses))
    return scores


def apply_filters(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    pairs_path = interim_dir / "pairs.parquet"
    if not pairs_path.is_file():
        raise FileNotFoundError(
            f"Transformed pairs not found: {pairs_path}. Run 'transform' first."
        )

    pairs = pd.read_parquet(pairs_path)
    required_columns = {"original_text", "transformed_text", "transformation_status"}
    missing_columns = required_columns - set(pairs.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Transformed pairs missing required columns: {missing}")

    min_ratio = float(cfg.filter.min_length_ratio)
    max_ratio = float(cfg.filter.max_length_ratio)
    if not 0 < min_ratio <= 1 <= max_ratio:
        raise ValueError(f"Invalid length ratio range: [{min_ratio}, {max_ratio}]")
    min_similarity = float(cfg.filter.min_similarity)
    if not -1 <= min_similarity <= 1:
        raise ValueError(f"filter.min_similarity must be in [-1, 1], got {min_similarity}")
    min_entailment = float(cfg.filter.min_entailment)
    if not 0 <= min_entailment <= 1:
        raise ValueError(f"filter.min_entailment must be in [0, 1], got {min_entailment}")

    result = pairs.copy()
    for column in FILTER_COLUMNS:
        result[column] = None

    valid = result.transformation_status.eq("ok") & result.transformed_text.notna()
    decision_changed = pd.Series(False, index=result.index)
    ratios = pd.Series(np.nan, index=result.index)
    similarities = pd.Series(np.nan, index=result.index)
    entailments = pd.Series(np.nan, index=result.index)
    if valid.any():
        originals = result.loc[valid, "original_text"].tolist()
        transformed_texts = result.loc[valid, "transformed_text"].tolist()
        detector = Detector(cfg.detector.model, device=cfg.detector.device)
        original = detector.predict(originals)
        transformed = detector.predict(transformed_texts)

        result.loc[valid, "original_predicted_label"] = original.labels.astype(int)
        result.loc[valid, "transformed_predicted_label"] = transformed.labels.astype(int)
        result.loc[valid, "original_p_chatgpt"] = original.probs.astype(float)
        result.loc[valid, "transformed_p_chatgpt"] = transformed.probs.astype(float)
        decision_changed[valid] = original.labels != transformed.labels
        ratios[valid] = [
            length_ratio(o, t) for o, t in zip(originals, transformed_texts, strict=True)
        ]
        similarities[valid] = semantic_similarity(
            originals, transformed_texts, cfg.filter.sbert_model, cfg.filter.device
        )
        entailments[valid] = nli_entailment(
            originals, transformed_texts, NliModel(cfg.filter.nli_model, cfg.filter.device)
        )

    result["length_ratio"] = ratios
    result["semantic_similarity"] = similarities
    result["nli_entailment"] = entailments
    checks = [
        ("transformation_rejected", ~valid),
        ("length_ratio_out_of_range", valid & ~ratios.between(min_ratio, max_ratio)),
        ("low_semantic_similarity", valid & (similarities < min_similarity)),
        ("low_nli_entailment", valid & (entailments < min_entailment)),
        ("detector_decision_changed", valid & decision_changed),
    ]
    result["filter_status"] = "accepted"
    result["filter_reason"] = "passed"
    for reason, failed in reversed(checks):
        result.loc[failed, "filter_status"] = "rejected"
        result.loc[failed, "filter_reason"] = reason

    out_path = interim_dir / "filtered_pairs.parquet"
    result.to_parquet(out_path, index=False)
    return out_path
