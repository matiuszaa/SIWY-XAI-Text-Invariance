import re
from collections import Counter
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

NUMBER_TOKEN = re.compile(r"(?<!\w)\d+(?:[,.]\d+)*(?:[/:\-]\d+)*(?!\w)")
NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
ENTITY_TOKEN = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:[-'][A-Za-z]+)*)\b")
NEGATION_TOKEN = re.compile(
    r"\b(?:no|non|not|never|neither|nor|without|cannot|can't|won't|doesn't|don't|isn't|aren't|"
    r"wasn't|weren't|shouldn't|wouldn't|couldn't|hasn't|haven't|hadn't|didn't)\b",
    flags=re.IGNORECASE,
)
WORD_TOKEN = re.compile(r"[A-Za-z]+")
ENTITY_STOPWORDS = {
    "A",
    "After",
    "All",
    "An",
    "And",
    "Are",
    "Before",
    "But",
    "Can",
    "Could",
    "Despite",
    "Did",
    "Do",
    "Does",
    "Even",
    "Finally",
    "For",
    "Had",
    "Has",
    "Have",
    "He",
    "Hello",
    "Hi",
    "How",
    "However",
    "I",
    "If",
    "In",
    "Is",
    "It",
    "No",
    "Not",
    "Or",
    "Our",
    "Overall",
    "She",
    "So",
    "Some",
    "That",
    "The",
    "There",
    "These",
    "They",
    "This",
    "Those",
    "Was",
    "We",
    "Were",
    "What",
    "When",
    "Where",
    "Which",
    "While",
    "Who",
    "Why",
    "Will",
    "Would",
    "Yes",
    "You",
    "Your",
}
RELATION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "but",
    "by",
    "for",
    "from",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "them",
    "they",
    "to",
    "very",
    "was",
    "were",
    "with",
    "would",
}

FILTER_COLUMNS = [
    "original_predicted_label",
    "transformed_predicted_label",
    "original_p_chatgpt",
    "transformed_p_chatgpt",
    "length_ratio",
    "semantic_similarity",
    "nli_entailment",
    "fact_preservation_reason",
    "relation_preservation_reason",
    "selected_candidate",
    "filter_status",
    "filter_reason",
]


def length_ratio(original: str, transformed: str) -> float:
    return len(transformed.split()) / len(original.split())


def _sentence_start(text: str, position: int) -> bool:
    prefix = text[:position].rstrip(" \t\n\"'([{")
    return not prefix or prefix[-1] in ".!?:"


def named_entity_tokens(text: str) -> set[str]:
    """Extract conservative name-like tokens without treating sentence openings as names."""
    matches = list(ENTITY_TOKEN.finditer(text))
    counts = Counter(match.group().lower() for match in matches)
    entities = set()
    for index, match in enumerate(matches):
        token = match.group()
        if token in ENTITY_STOPWORDS:
            continue
        adjacent_title = False
        for neighbor in (index - 1, index + 1):
            if not 0 <= neighbor < len(matches):
                continue
            left, right = sorted((index, neighbor))
            between = text[matches[left].end() : matches[right].start()]
            if (
                re.fullmatch(r"[\s\"'\-]*", between)
                and matches[neighbor].group() not in ENTITY_STOPWORDS
                and not matches[neighbor].group().isupper()
            ):
                adjacent_title = True
        if (
            token.isupper()
            or not _sentence_start(text, match.start())
            or counts[token.lower()] > 1
            or adjacent_title
        ):
            entities.add(token.lower())
    return entities


def numeric_tokens(text: str) -> set[str]:
    tokens = set(NUMBER_TOKEN.findall(text))
    words = re.findall(r"\b[A-Za-z]+\b", text.lower())
    return tokens | {NUMBER_WORDS[word] for word in words if word in NUMBER_WORDS}


def fact_preservation_violations(original: str, transformed: str) -> list[str]:
    original_numbers = numeric_tokens(original)
    transformed_numbers = numeric_tokens(transformed)
    original_entities = named_entity_tokens(original)
    transformed_entities = named_entity_tokens(transformed)
    original_has_negation = bool(NEGATION_TOKEN.search(original))
    transformed_has_negation = bool(NEGATION_TOKEN.search(transformed))
    violations = []
    if original_numbers != transformed_numbers:
        violations.append("numbers")
    if original_entities != transformed_entities:
        violations.append("named_entities")
    if original_has_negation != transformed_has_negation:
        violations.append("negations")
    return violations


def _relation_stem(token: str) -> str:
    """Use a deliberately small normalizer for words following explicit negation."""
    token = token.lower()
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def negated_relation_heads(text: str) -> set[str]:
    """Extract the first content word after each explicit negation."""
    heads = set()
    for negation in NEGATION_TOKEN.finditer(text):
        for token in WORD_TOKEN.findall(text[negation.end() :]):
            if token.lower() not in RELATION_STOPWORDS:
                heads.add(_relation_stem(token))
                break
    return heads


def relation_preservation_violations(original: str, transformed: str) -> list[str]:
    """Flag incompatible predicates in explicitly negated relations when both exist."""
    original_heads = negated_relation_heads(original)
    transformed_heads = negated_relation_heads(transformed)
    if original_heads and transformed_heads and original_heads.isdisjoint(transformed_heads):
        return ["negated_relation"]
    return []


def transformed_candidates(value: object, fallback: str) -> list[str]:
    if isinstance(value, list | tuple | np.ndarray):
        candidates = [str(candidate).strip() for candidate in value if str(candidate).strip()]
        if candidates:
            return candidates
    return [fallback]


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
    check_facts = bool(cfg.filter.get("fact_preservation", True))
    check_negated_relations = bool(cfg.filter.get("negated_relation_preservation", False))
    fact_transformations = set(
        cfg.filter.get(
            "fact_preservation_transformations", ["synonyms", "backtranslation", "paraphrase"]
        )
    )

    result = pairs.copy()
    for column in FILTER_COLUMNS:
        result[column] = None

    valid = result.transformation_status.eq("ok") & result.transformed_text.notna()
    decision_changed = pd.Series(False, index=result.index)
    ratios = pd.Series(np.nan, index=result.index)
    similarities = pd.Series(np.nan, index=result.index)
    entailments = pd.Series(np.nan, index=result.index)
    fact_reasons = pd.Series(None, index=result.index, dtype="object")
    relation_reasons = pd.Series(None, index=result.index, dtype="object")
    if valid.any():
        candidate_owners, candidate_ranks, candidate_texts = [], [], []
        for owner in result.index[valid]:
            candidates = transformed_candidates(
                result.at[owner, "transformed_candidates"]
                if "transformed_candidates" in result
                else None,
                result.at[owner, "transformed_text"],
            )
            candidate_owners.extend([owner] * len(candidates))
            candidate_ranks.extend(range(len(candidates)))
            candidate_texts.extend(candidates)

        originals = [result.at[owner, "original_text"] for owner in candidate_owners]
        transformations = [
            result.at[owner, "transformation"] if "transformation" in result else None
            for owner in candidate_owners
        ]
        detector = Detector(cfg.detector.model, device=cfg.detector.device)
        original = detector.predict(originals)
        transformed = detector.predict(candidate_texts)
        candidate_ratios = np.array(
            [length_ratio(o, t) for o, t in zip(originals, candidate_texts, strict=True)]
        )
        candidate_similarities = semantic_similarity(
            originals, candidate_texts, cfg.filter.sbert_model, cfg.filter.device
        )
        candidate_entailments = nli_entailment(
            originals, candidate_texts, NliModel(cfg.filter.nli_model, cfg.filter.device)
        )
        candidate_facts = [
            ",".join(fact_preservation_violations(original_text, transformed_text)) or None
            if check_facts and (transformation is None or transformation in fact_transformations)
            else None
            for original_text, transformed_text, transformation in zip(
                originals, candidate_texts, transformations, strict=True
            )
        ]
        candidate_relations = [
            ",".join(relation_preservation_violations(original_text, transformed_text)) or None
            if check_negated_relations
            and (transformation is None or transformation in fact_transformations)
            else None
            for original_text, transformed_text, transformation in zip(
                originals, candidate_texts, transformations, strict=True
            )
        ]
        candidate_changed = original.labels != transformed.labels
        candidate_ok = (
            (candidate_ratios >= min_ratio)
            & (candidate_ratios <= max_ratio)
            & np.array([reason is None for reason in candidate_facts])
            & np.array([reason is None for reason in candidate_relations])
            & (candidate_similarities >= min_similarity)
            & (candidate_entailments >= min_entailment)
            & ~candidate_changed
        )

        for owner in result.index[valid]:
            positions = [index for index, value in enumerate(candidate_owners) if value == owner]
            passing = [index for index in positions if candidate_ok[index]]
            selected = max(
                passing or positions,
                key=lambda index: (
                    int(candidate_ok[index]),
                    int(min_ratio <= candidate_ratios[index] <= max_ratio),
                    int(candidate_facts[index] is None),
                    int(candidate_relations[index] is None),
                    int(candidate_similarities[index] >= min_similarity),
                    int(candidate_entailments[index] >= min_entailment),
                    int(not candidate_changed[index]),
                    candidate_entailments[index],
                    candidate_similarities[index],
                    -candidate_ranks[index],
                ),
            )
            text = candidate_texts[selected]
            result.at[owner, "transformed_text"] = text
            if "transformed_n_words" in result:
                result.at[owner, "transformed_n_words"] = len(text.split())
            result.at[owner, "selected_candidate"] = candidate_ranks[selected]
            result.at[owner, "original_predicted_label"] = int(original.labels[selected])
            result.at[owner, "transformed_predicted_label"] = int(transformed.labels[selected])
            result.at[owner, "original_p_chatgpt"] = float(original.probs[selected])
            result.at[owner, "transformed_p_chatgpt"] = float(transformed.probs[selected])
            decision_changed.at[owner] = bool(candidate_changed[selected])
            ratios.at[owner] = candidate_ratios[selected]
            similarities.at[owner] = candidate_similarities[selected]
            entailments.at[owner] = candidate_entailments[selected]
            fact_reasons.at[owner] = candidate_facts[selected]
            relation_reasons.at[owner] = candidate_relations[selected]

    result["length_ratio"] = ratios
    result["semantic_similarity"] = similarities
    result["nli_entailment"] = entailments
    result["fact_preservation_reason"] = fact_reasons
    result["relation_preservation_reason"] = relation_reasons
    fact_failed = valid & fact_reasons.notna()
    relation_failed = valid & relation_reasons.notna()
    checks = [
        ("transformation_rejected", ~valid),
        ("length_ratio_out_of_range", valid & ~ratios.between(min_ratio, max_ratio)),
        ("fact_preservation_failed", fact_failed),
        ("relation_preservation_failed", relation_failed),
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
