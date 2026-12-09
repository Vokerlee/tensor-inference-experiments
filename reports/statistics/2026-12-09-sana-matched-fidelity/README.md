# Complete matched-input SANA fidelity observations

[Index](index.json) binds eight complete compressed statistical payloads;
[evidence](evidence.json) binds four trace containers and shared conditioning.
No numerical record is truncated. The first capture report retains its failure;
only independently checked completed two-step traces are selected.

Each trace contains actual model inputs, literal argument metadata, finite
BF16-reference and activation-only A8/A4 outputs, and native final latents.
BF16 values are stored exactly as FP32 decoded arrays. Quantizer records retain
all current group-range/shape statistics. The second capture records scheduler
configuration and native angles. No model checkpoint is included.

Analysis retains all three anchor positions, a geometry-only selected anchor,
dense/channel-mean correction, paid paired anchors, high-only caches, physical
curvature, residual drift and per-step residual geometry. Withheld high outputs
evaluate the controls and do not select an anchor.

From the experiments root with the pinned installed environment, replay needs
CUDA but no model weights or network access:

```sh
archive=reports/statistics/2026-12-09-sana-matched-fidelity/results
.venv/bin/python scripts/analyze_sana_fidelity_outputs.py \
    --capture "$archive/sana-matched-fidelity-20261209/report.json.gz" \
        "$archive/sana-matched-fidelity-4step-20261209/report.json.gz" \
    --context "$archive/sana-matched-fidelity-4step-20261209/report.json.gz" \
    --allow-completed-prefix \
    --output results/sana-fidelity-replay-review
```

Use a fresh output directory and the local resource guard. Replay checks all 12
BF16 inputs, actual timesteps and four final latents bit for bit. Source
revisions/hashes and package versions are retained. The analysis does not execute
changed-state low-precision sampling or establish generation quality or energy.

Resource observations include both model jobs' nonzero soft-limit pressure,
absence of hard-limit/OOM events and Windows free-space minima. Seven measured
job records distinguish the original failed capture from successful analysis.
No failed campaign is relabelled as successful.

[Interpretation](../../2026-12-09-sana-matched-fidelity.md).
