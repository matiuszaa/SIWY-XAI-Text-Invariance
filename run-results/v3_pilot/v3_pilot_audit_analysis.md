# Paraphrase v3 pilot:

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
