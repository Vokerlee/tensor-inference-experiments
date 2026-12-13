# Positive response evidence: first storage failure

The frozen source `6eb193e9157b1c7e9f522d5da5db114b9b35bb1b` passed eight contract tests in hosted run [49140028083](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49140028083). The producer then rejected its 13,793,834-byte JSON directory against the fixed 8 MiB raw-member budget. The independent numerical auditor did not run.

The complete hosted log is retained, including the exporter failure. The exporter rejected the same oversized directory, so the numerical payload from this first run is unavailable; this record must not be presented as complete numerical evidence. No model or target-device performance result follows.

A storage-only correction packs integer arrays, repeated runs and scalar instruction words losslessly. A separately frozen rerun keeps the scientific cases, arithmetic, tolerances and resource limits unchanged. This corrects the evidence encoding rather than tuning numerical outcomes.
