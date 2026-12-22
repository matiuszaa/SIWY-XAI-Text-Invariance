# Paraphrase v3.1 pilot: AI-assisted audit

This is an AI-assisted semantic review, not a human validation. The original blind review CSV remains unchanged; annotations are in `filter_audit_ai_assessment.csv`.

## Pilot result

V3.1 processed the same 50 texts as v3. It retained five generated candidates per text, increased the bidirectional NLI threshold from 0.5 to 0.7, and enabled the opt-in negated-relation guard.

| Version | Accepted pairs | Acceptance rate |
|---|---:|---:|
| v3 | 16/50 | 32% |
| v3.1 | 13/50 | 26% |

The stricter policy deliberately removes three extra pairs. It rejected three candidates for changed negated relations.

## Stratified audit

The blind sample contains 10 accepted pairs, 10 fact-rule rejections, and all 3 relation-rule rejections.

| Filter outcome | Meaning preserved (`tak`) | Meaning changed (`nie`) |
|---|---:|---:|
| Accepted | 10/10 (100%) | 0/10 (0%) |
| Rejected: fact preservation | 7/10 (70%) | 3/10 (30%) |
| Rejected: negated relation | 1/3 (33%) | 2/3 (67%) |

## Comparison with v3 audit

| Version | Accepted pairs that preserve meaning | Genuine meaning changes among fact-rule rejections |
|---|---:|---:|
| v3 | 7/10 (70%) | 3/10 (30%) |
| v3.1 | 10/10 (100%) | 3/10 (30%) |

The new relation guard removed two clearly broken paraphrases in the audit, including a corrupted medication statement. It also falsely rejected one usable pair, so it is a precision-oriented safety rule rather than a complete semantic validator.

## Decision

The AI-assisted audit supports v3.1 over v3: it trades three accepted pairs for a materially cleaner accepted set. Keep the five-candidate strategy and use v3.1 for the next full run. A larger human blind validation remains desirable before presenting the final results as fully validated.
