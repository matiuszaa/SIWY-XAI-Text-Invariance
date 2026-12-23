# Full v3.1 filter audit: AI-assisted assessment

This is an AI-assisted semantic review, not a human validation. The blind source review remains unchanged in `filter_audit_review.csv`; the AI annotations are in `filter_audit_ai_assessment.csv`.

## Population after filtering

The full run contains 200 paraphrase pairs. The filter accepted 43 pairs (21.5%).

| Filter outcome | Pair count |
|---|---:|
| Accepted | 43 |
| Rejected: fact preservation | 87 |
| Rejected: negated relation preservation | 27 |
| Other rejections (length, SBERT, NLI, detector decision) | 43 |

## Blind stratified audit

The audit evaluates 15 accepted pairs, 15 fact-preservation rejections, and 15 negated-relation rejections.

| Filter outcome | Meaning preserved (`tak`) | Meaning changed (`nie`) | Interpretation |
|---|---:|---:|---|
| Accepted | 15/15 (100%) | 0/15 (0%) | The accepted sample is semantically clean. |
| Rejected: fact preservation | 8/15 (53%) | 7/15 (47%) | The rule catches errors but is conservative. |
| Rejected: negated relation | 8/15 (53%) | 7/15 (47%) | The rule catches errors but also rejects usable paraphrases. |

## Decision

The full audit reproduces the pilot's key result: the five-candidate v3.1 selector produces a high-quality accepted set. It is appropriate to run XAI for the 43 accepted pairs.

The two fact-oriented rules should not be loosened during this run because doing so would alter the validated input set. Their false-rejection rate should instead be addressed in a later filter-improvement experiment, with a separate pilot and audit.
