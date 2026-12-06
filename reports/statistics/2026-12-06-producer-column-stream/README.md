# Exact producer columns and actual receiving products

[Index](index.json) preserves the completed pilot,48-operator replay and independent
source/column audit. [Evidence](evidence.json) binds eight attachments: commands/
logs plus the offline summary script/data. The capsule is approximately1.06 MB;
existing tensors, weights and output arrays are hash-bound rather than copied.

All4,521,984 finalFP32 words,4320 integer/scaled leaves and350,313 actualI8
products match the preceding zero-aware stream. Independent source/B-matrix
oracles reconstruct65,536,000 retained first-stageI16 values. Twenty-three
combined tests pass. These are frozen-operator checks, not new full-network
quality, physical cache packing, target cycles or energy measurements.

At public source `285874f97250c3d7fa6cae19a942038d261c3f16`, with preceding
reports, captured patches and cached weights:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_producer_online_receiver.py --source results/producer-stripe-receiver-20261205/report.json --stream-proof results/producer-coordinate-stream-20261206/report.json --zero-aware-headers --column-cache --reference-composition results/producer-zero-header-full48-20261206/report.json --output results/producer-column-full48-20261206
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_producer_column_receiver.py --source results/producer-column-full48-20261206/report.json --output results/producer-column-audit-20261206
```

Use fresh destinations. Saved receiving commands cap memory at1800 MB/high1500 MB;
audit at1000 MB, no swap, two CPU cores. Summary widths are offline diagnostics:
the executed cache is INT16. Hypothetical narrower packing and width metadata
are not credited as implemented memory/bandwidth gains. See the
[tradeoff report](../../2026-12-06-producer-column-stream.md).
