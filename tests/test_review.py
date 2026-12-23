import pandas as pd
import pytest
from omegaconf import OmegaConf

from xai_inv.review import (
    AUDIT_KEY_COLUMNS,
    BLIND_REVIEW_COLUMNS,
    REVIEW_COLUMNS,
    export_filter_audit_sample,
    export_review_sample,
    parse_answer,
    sample_filter_audit,
    sample_for_review,
    summarize_review,
    threshold_table,
)


@pytest.fixture
def pairs():
    rows = []
    for name, n in [("backtranslation", 10), ("paraphrase", 10), ("synonyms", 2)]:
        for i in range(n):
            rows.append(
                {
                    "pair_id": f"t{i}-{name}",
                    "transformation": name,
                    "original_text": f"original {i}",
                    "transformed_text": f"{name} {i}",
                    "semantic_similarity": 0.9,
                    "nli_entailment": 0.9,
                    "filter_status": "accepted",
                }
            )
    rows.append({**rows[0], "pair_id": "bad-paraphrase", "semantic_similarity": None})
    return pd.DataFrame(rows)


def test_sample_for_review_is_stratified_and_blind(pairs):
    sample = sample_for_review(pairs, n_pairs=9, seed=0)

    assert sample.columns.tolist() == REVIEW_COLUMNS
    counts = sample.pair_id.str.split("-").str[-1].value_counts().to_dict()
    assert counts == {"backtranslation": 3, "paraphrase": 3, "synonyms": 2}
    assert "bad-paraphrase" not in sample.pair_id.tolist()
    assert (sample.meaning_preserved == "").all()


def test_sample_for_review_is_deterministic(pairs):
    a = sample_for_review(pairs, n_pairs=6, seed=1)
    b = sample_for_review(pairs, n_pairs=6, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_filter_audit_sample_is_blind_and_balanced():
    rows = []
    for transformation in ["backtranslation", "paraphrase"]:
        for status, reason, n in [
            ("accepted", "passed", 3),
            ("rejected", "fact_preservation_failed", 2),
        ]:
            for index in range(n):
                rows.append(
                    {
                        "pair_id": f"{transformation}-{reason}-{index}",
                        "transformation": transformation,
                        "original_text": "original",
                        "transformed_text": "transformed",
                        "filter_status": status,
                        "filter_reason": reason,
                        "fact_preservation_reason": "numbers" if status == "rejected" else None,
                    }
                )

    review, key = sample_filter_audit(pd.DataFrame(rows), n_per_stratum=2, seed=7)

    assert review.columns.tolist() == BLIND_REVIEW_COLUMNS
    assert key.columns.tolist() == AUDIT_KEY_COLUMNS
    assert len(review) == len(key) == 8
    assert set(review.review_id) == set(key.review_id)
    assert "transformation" not in review.columns
    assert "filter_status" not in review.columns
    assert key.groupby(["transformation", "filter_reason"]).size().to_dict() == {
        ("backtranslation", "fact_preservation_failed"): 2,
        ("backtranslation", "passed"): 2,
        ("paraphrase", "fact_preservation_failed"): 2,
        ("paraphrase", "passed"): 2,
    }


def test_export_filter_audit_sample_writes_review_and_key(tmp_path):
    pairs = pd.DataFrame(
        {
            "pair_id": ["accepted", "fact"],
            "transformation": ["synonyms", "synonyms"],
            "original_text": ["a", "a"],
            "transformed_text": ["b", "b"],
            "filter_status": ["accepted", "rejected"],
            "filter_reason": ["passed", "fact_preservation_failed"],
            "fact_preservation_reason": [None, "numbers"],
        }
    )
    pairs.to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    cfg = OmegaConf.create({"seed": 42, "paths": {"interim": str(tmp_path)}})

    review_path, key_path = export_filter_audit_sample(cfg, force=True)

    assert review_path.is_file()
    assert key_path.is_file()


def test_export_review_sample_does_not_overwrite_annotations(tmp_path, pairs):
    pairs.to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    cfg = OmegaConf.create(
        {"seed": 42, "paths": {"interim": str(tmp_path)}, "review": {"n_pairs": 4}}
    )

    out_path = export_review_sample(cfg)
    assert len(pd.read_csv(out_path)) == 4

    with pytest.raises(FileExistsError):
        export_review_sample(cfg)
    export_review_sample(cfg, force=True)


@pytest.mark.parametrize(
    ("value", "expected"), [("Tak", True), (" y ", True), ("0", False), ("nie", False), ("", None)]
)
def test_parse_answer(value, expected):
    assert parse_answer(value) is expected


def test_parse_answer_rejects_unknown_value():
    with pytest.raises(ValueError, match="maybe"):
        parse_answer("maybe")


def test_threshold_table_counts_kept_and_lost_pairs():
    annotated = pd.DataFrame(
        {"semantic_similarity": [0.95, 0.9, 0.85, 0.8], "meaning_preserved": [1, 0, 1, 0]}
    )

    table = threshold_table(annotated, [0.8, 0.9, 0.99])

    assert table.kept.tolist() == [4, 2, 0]
    assert table.good_kept.tolist() == [2, 1, 0]
    assert table.bad_kept.tolist() == [2, 1, 0]
    assert table.good_lost.tolist() == [0, 1, 2]
    assert table.precision.tolist()[:2] == [0.5, 0.5]
    assert pd.isna(table.precision.iloc[2])
    assert table.recall.tolist() == [1.0, 0.5, 0.0]


def test_threshold_table_uses_given_score_column():
    annotated = pd.DataFrame(
        {
            "semantic_similarity": [0.9, 0.9],
            "nli_entailment": [0.95, 0.1],
            "meaning_preserved": [1, 0],
        }
    )

    table = threshold_table(annotated, [0.5], column="nli_entailment")

    assert table.kept.tolist() == [1]
    assert table.precision.tolist() == [1.0]


def test_summarize_review_joins_hidden_scores(tmp_path, pairs):
    pairs.loc[pairs.pair_id.eq("t1-paraphrase"), ["semantic_similarity", "nli_entailment"]] = [
        0.8,
        0.2,
    ]
    pairs.to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    pd.DataFrame(
        {
            "pair_id": ["t0-paraphrase", "t1-paraphrase", "t0-synonyms"],
            "original_text": ["a", "b", "c"],
            "transformed_text": ["a", "b", "c"],
            "meaning_preserved": ["tak", "nie", ""],
            "notes": ["", "lost the | negation", ""],
        }
    ).to_csv(tmp_path / "review.csv", index=False)
    cfg = OmegaConf.create(
        {
            "name": "test",
            "paths": {"interim": str(tmp_path)},
            "review": {"thresholds": [0.85], "nli_thresholds": [0.5]},
        }
    )

    report = summarize_review(cfg).read_text(encoding="utf-8")

    assert "Annotated pairs: 2 / 3" in report
    assert "| paraphrase | 2 | 1 |" in report
    sbert, nli = report.split("## NLI threshold")
    assert "| 0.85 | 1 | 1 | 0 | 0 | 1.000 | 1.000 |" in sbert
    assert "| 0.50 | 1 | 1 | 0 | 0 | 1.000 | 1.000 |" in nli
    assert "| t1-paraphrase | 0.800 | 0.200 | lost the \\| negation |" in nli


def test_summarize_review_requires_annotations(tmp_path, pairs):
    pairs.to_parquet(tmp_path / "filtered_pairs.parquet", index=False)
    pairs.assign(meaning_preserved="", notes="")[REVIEW_COLUMNS].to_csv(
        tmp_path / "review.csv", index=False
    )
    cfg = OmegaConf.create({"name": "test", "paths": {"interim": str(tmp_path)}})

    with pytest.raises(ValueError, match="No annotated pairs"):
        summarize_review(cfg)
