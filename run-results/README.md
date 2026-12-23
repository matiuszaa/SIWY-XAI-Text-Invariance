# Commit-ready run results

This directory is a version-controlled copy of the experiment artifacts that were originally
written under `data/interim/` (which is intentionally ignored by Git).

## Contents

| Directory | Source run | Role |
|---|---|---|
| `v1_preliminary` | `full-xai-invariance` | Initial full baseline. It lacks fact-preservation filtering and is preliminary only. |
| `v2_pilot` | `pilot-v2` | Pilot used while calibrating the filtering protocol. |
| `v2_final` | `full-xai-invariance-v2` | Final three-transformation run: synonyms, back-translation, paraphrase. |
| `v3_pilot` | `paraphrase-v3` | Five-candidate paraphrase pilot. |
| `v3_1_pilot` | `paraphrase-v3.1` | Stricter five-candidate paraphrase pilot. |
| `v3_1_final` | `full-xai-invariance-v3.1` | Final full paraphrase run with XAI, metrics, and audit. |
| `final_summary` | `final-summary` | Cross-run figures and acceptance-rate table. |

