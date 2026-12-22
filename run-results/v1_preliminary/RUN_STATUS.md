# Run status: preliminary (v1)

This directory contains the full run completed on 2026-12-13 **before** the
fact-preservation filter was introduced.

It used length ratio, SBERT, bidirectional NLI, and detector-decision filters.
It did not reject transformations that changed protected numbers, named entities,
acronyms, or negations.

Use these files as a baseline / sensitivity analysis only. Do not mix their
metrics with the next run, which should be treated as the final protocol.
