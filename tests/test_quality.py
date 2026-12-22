import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from xai_inv import quality
from xai_inv.detector import Predictions


def make_cfg(path, min_ratio=0.7, max_ratio=1.3, min_similarity=0.85, min_entailment=0.5):
    return OmegaConf.create(
        {
            "paths": {"interim": str(path)},
            "detector": {"model": "test", "device": "cpu"},
            "filter": {
                "min_length_ratio": min_ratio,
                "max_length_ratio": max_ratio,
                "sbert_model": "sbert",
                "min_similarity": min_similarity,
                "nli_model": "nli",
                "min_entailment": min_entailment,
                "device": "cpu",
            },
        }
    )


class FakeDetector:
    def __init__(self, model, device):
        assert (model, device) == ("test", "cpu")
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        assert len(texts) == 5
        if self.calls == 1:
            return Predictions(np.array([0, 1, 1, 0, 0]), np.array([0.1, 0.9, 0.8, 0.3, 0.2]))
        return Predictions(np.array([0, 0, 0, 1, 0]), np.array([0.2, 0.4, 0.3, 0.6, 0.1]))


def fake_similarity(originals, transformed, model_name, device):
    assert (model_name, device) == ("sbert", "cpu")
    assert len(originals) == len(transformed) == 5
    return np.array([0.95, 0.9, 0.9, 0.5, 0.9])


class FakeNliModel:
    def __init__(self, model_name, device):
        assert (model_name, device) == ("nli", "cpu")


def fake_entailment(originals, transformed, entail):
    assert isinstance(entail, FakeNliModel)
    assert len(originals) == len(transformed) == 5
    return np.array([0.9, 0.2, 0.9, 0.9, 0.1])


def test_length_ratio():
    assert quality.length_ratio("a b c d", "a b c") == 0.75


def test_fact_preservation_detects_changed_numbers_entities_and_negations():
    original = "They did not sell 2 Acutret tablets in Canada."

    assert quality.fact_preservation_violations(original, original) == []
    assert quality.fact_preservation_violations(
        "They did not sell 2 Acutret tablets in Canada.",
        "They did not sell 3 Acutret tablets in Canada.",
    ) == ["numbers"]
    assert quality.fact_preservation_violations(
        "They did not sell 2 Acutret tablets in Canada.",
        "They did not sell 2 Acutret tablets in Britain.",
    ) == ["named_entities"]
    assert quality.fact_preservation_violations(
        "They did not sell 2 Acutret tablets in Canada.",
        "They sold 2 Acutret tablets in Canada.",
    ) == ["negations"]


def test_fact_preservation_ignores_sentence_initial_common_words_and_terminal_punctuation():
    original = "Electricity changed in 2008. Trajectory remained stable."
    transformed = "Current changed in 2008, and trajectory remained stable."

    assert quality.fact_preservation_violations(original, transformed) == []


def test_fact_preservation_normalizes_number_words_and_negation_forms():
    original = "The bank has 2 accounts and will not close them."
    transformed = "The bank has two accounts and won't close them."

    assert quality.fact_preservation_violations(original, transformed) == []


def test_numeric_tokens_normalizes_spelled_numbers():
    assert quality.numeric_tokens("two accounts, 2 loans, and 12 months") == {"2", "12"}


def test_relation_preservation_detects_changed_negated_predicate():
    assert quality.relation_preservation_violations(
        "A doctor cannot recommend treatment.", "The rash does not require treatment."
    ) == ["negated_relation"]
    assert quality.relation_preservation_violations(
        "Planes do not sink easily.", "Planes are not susceptible to sinking."
    ) == ["negated_relation"]
    assert (
        quality.relation_preservation_violations(
            "Planes do not sink easily.", "Planes do not sink quickly."
        )
        == []
    )


def test_semantic_similarity_is_cosine_of_embeddings(monkeypatch):
    embeddings = {
        "a": [1.0, 0.0],
        "b": [0.0, 1.0],
        "c": [0.6, 0.8],
    }

    class FakeSentenceTransformer:
        def __init__(self, model_name, device):
            assert (model_name, device) == ("sbert", "cpu")

        def encode(self, texts, convert_to_tensor, normalize_embeddings):
            assert convert_to_tensor and normalize_embeddings
            return torch.tensor([embeddings[t] for t in texts])

    monkeypatch.setattr(quality, "SentenceTransformer", FakeSentenceTransformer)

    result = quality.semantic_similarity(["a", "a", "c"], ["a", "b", "a"], "sbert", "cpu")

    np.testing.assert_allclose(result, [1.0, 0.0, 0.6])


def test_apply_filters_records_first_failed_check(tmp_path, monkeypatch):
    pd.DataFrame(
        {
            "pair_id": ["stable", "changed", "short", "different", "unentailed", "invalid"],
            "original_text": ["a b c d", "a b c d", "a b c d", "a b c d", "a b c d", "bad"],
            "transformed_text": ["a b x d", "a x c d", "a b", "w x y z", "a b c e", None],
            "transformation_status": ["ok", "ok", "ok", "ok", "ok", "rejected"],
        }
    ).to_parquet(tmp_path / "pairs.parquet", index=False)
    monkeypatch.setattr(quality, "Detector", FakeDetector)
    monkeypatch.setattr(quality, "semantic_similarity", fake_similarity)
    monkeypatch.setattr(quality, "NliModel", FakeNliModel)
    monkeypatch.setattr(quality, "nli_entailment", fake_entailment)

    out_path = quality.apply_filters(make_cfg(tmp_path))
    result = pd.read_parquet(out_path)

    assert out_path == tmp_path / "filtered_pairs.parquet"
    assert result.filter_status.tolist() == ["accepted"] + ["rejected"] * 5
    assert result.filter_reason.tolist() == [
        "passed",
        "low_nli_entailment",
        "length_ratio_out_of_range",
        "low_semantic_similarity",
        "low_nli_entailment",
        "transformation_rejected",
    ]
    assert result.length_ratio.tolist()[:5] == [1.0, 1.0, 0.5, 1.0, 1.0]
    assert result.semantic_similarity.tolist()[:5] == [0.95, 0.9, 0.9, 0.5, 0.9]
    assert result.nli_entailment.tolist()[:5] == [0.9, 0.2, 0.9, 0.9, 0.1]
    columns = ["length_ratio", "semantic_similarity", "nli_entailment", "original_p_chatgpt"]
    assert result.iloc[5][columns].isna().all()
    assert result.original_predicted_label.tolist()[:5] == [0, 1, 1, 0, 0]
    assert result.transformed_predicted_label.tolist()[:5] == [0, 0, 0, 1, 0]
    assert result.original_p_chatgpt.tolist()[:5] == [0.1, 0.9, 0.8, 0.3, 0.2]
    assert result.transformed_p_chatgpt.tolist()[:5] == [0.2, 0.4, 0.3, 0.6, 0.1]


def test_apply_filters_rejects_changed_facts(tmp_path, monkeypatch):
    pd.DataFrame(
        {
            "original_text": ["They did not sell 2 Acutret tablets in Canada."],
            "transformed_text": ["They sold 3 Acutret tablets in Britain."],
            "transformation_status": ["ok"],
        }
    ).to_parquet(tmp_path / "pairs.parquet", index=False)

    class OneDetector:
        def __init__(self, model, device):
            pass

        def predict(self, texts):
            return Predictions(np.array([0]), np.array([0.1]))

    class OneNliModel:
        def __init__(self, model_name, device):
            pass

    monkeypatch.setattr(quality, "Detector", OneDetector)
    monkeypatch.setattr(quality, "semantic_similarity", lambda *args: np.array([0.99]))
    monkeypatch.setattr(quality, "NliModel", OneNliModel)
    monkeypatch.setattr(quality, "nli_entailment", lambda *args: np.array([0.99]))

    result = pd.read_parquet(quality.apply_filters(make_cfg(tmp_path)))

    assert result.filter_reason.tolist() == ["fact_preservation_failed"]
    assert result.fact_preservation_reason.tolist() == ["numbers,named_entities,negations"]


def test_apply_filters_selects_the_best_passing_candidate(tmp_path, monkeypatch):
    pd.DataFrame(
        {
            "transformation": ["paraphrase"],
            "original_text": ["a b c d"],
            "transformed_text": ["a b"],
            "transformed_candidates": [["a b", "a b c e"]],
            "transformation_status": ["ok"],
        }
    ).to_parquet(tmp_path / "pairs.parquet", index=False)

    class CandidateDetector:
        def __init__(self, model, device):
            pass

        def predict(self, texts):
            return Predictions(np.zeros(len(texts), dtype=int), np.full(len(texts), 0.1))

    class CandidateNliModel:
        def __init__(self, model_name, device):
            pass

    monkeypatch.setattr(quality, "Detector", CandidateDetector)
    monkeypatch.setattr(quality, "semantic_similarity", lambda *args: np.array([0.99, 0.99]))
    monkeypatch.setattr(quality, "NliModel", CandidateNliModel)
    monkeypatch.setattr(quality, "nli_entailment", lambda *args: np.array([0.2, 0.99]))

    result = pd.read_parquet(quality.apply_filters(make_cfg(tmp_path)))

    assert result.filter_status.tolist() == ["accepted"]
    assert result.transformed_text.tolist() == ["a b c e"]
    assert result.selected_candidate.tolist() == [1]


def test_nli_entailment_is_minimum_over_sentences_in_both_directions():
    calls = []
    scores = {"One. Two.": {"Uno.": 0.9}, "Uno.": {"One.": 0.8, "Two.": 0.3}, "Same.": {"Same.": 1}}

    def entail(premises, hypotheses):
        calls.extend(zip(premises, hypotheses, strict=True))
        return np.array([scores[p][h] for p, h in zip(premises, hypotheses, strict=True)])

    result = quality.nli_entailment(["One. Two.", "Same."], ["Uno.", "Same."], entail)

    np.testing.assert_allclose(result, [0.3, 1.0])
    assert calls == [
        ("Uno.", "One."),
        ("Uno.", "Two."),
        ("One. Two.", "Uno."),
        ("Same.", "Same."),
        ("Same.", "Same."),
    ]


@pytest.mark.parametrize(
    ("min_ratio", "max_ratio", "min_similarity", "min_entailment", "message"),
    [
        (0.0, 1.3, 0.85, 0.5, "length ratio"),
        (1.2, 1.3, 0.85, 0.5, "length ratio"),
        (0.7, 0.9, 0.85, 0.5, "length ratio"),
        (0.7, 1.3, 1.5, 0.5, "min_similarity"),
        (0.7, 1.3, 0.85, 1.5, "min_entailment"),
    ],
)
def test_apply_filters_rejects_invalid_thresholds(
    tmp_path, min_ratio, max_ratio, min_similarity, min_entailment, message
):
    pd.DataFrame(
        {"original_text": ["a"], "transformed_text": ["b"], "transformation_status": ["ok"]}
    ).to_parquet(tmp_path / "pairs.parquet", index=False)
    with pytest.raises(ValueError, match=message):
        quality.apply_filters(
            make_cfg(tmp_path, min_ratio, max_ratio, min_similarity, min_entailment)
        )
