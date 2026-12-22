# Paraphrase v3 pilot: AI-assisted audit

This is an AI-assisted semantic review, not a human validation. The assessment file is `filter_audit_ai_assessment.csv`; the original blind review CSV remains unchanged.

## Audited sample

The stratified sample contains 20 of the 50 transformed texts: 10 accepted pairs and 10 pairs rejected by `fact_preservation_failed`.

| Filter outcome | Meaning preserved (`tak`) | Meaning changed (`nie`) | Interpretation |
|---|---:|---:|---|
| Accepted | 7/10 (70%) | 3/10 (30%) | Three weak paraphrases passed the current fact checks. |
| Rejected: fact preservation | 7/10 (70%) | 3/10 (30%) | The rule rejected three genuine meaning changes, but also seven usable paraphrases. |

## Comparison with v2 post-tuning pilot

| Pilot | Accepted pairs in full 50-text pilot | Audited accepted pairs that preserve meaning | Audited fact-filter rejections that are genuine meaning changes |
|---|---:|---:|---:|
| v2 post-tuning | 11/50 | 12/15 (80%) | 7/10 (70%) |
| v3, five candidates | 16/50 | 7/10 (70%) | 3/10 (30%) |

V3 improves raw acceptance from 11 to 16 pairs (+45%), but this audit does not yet support a full v3 run: the accepted-pair quality is lower and the fact rule is much more conservative in this sample. The candidate selector must be improved before scaling.

## Recommended next change

Retain the five candidates, but score them more conservatively: make bidirectional NLI the primary ranking signal and add a rejection for candidate text containing malformed or contradictory key relations. Then rerun the same 50-text pilot and audit another balanced sample before the full XAI run.
