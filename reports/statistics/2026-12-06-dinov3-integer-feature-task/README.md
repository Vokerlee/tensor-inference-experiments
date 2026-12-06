# DINOv3 integer task and partial inventories

Two completed campaigns retain a ten-query pilot and the complete 100-query
CIFAR100 allocation. All nine cases have 384-dimensional descriptors, task
predictions, five nearest gallery indices/similarities and per-query errors.
The fixed 2000-image BF16 gallery is reused from the
[existing task capsule](../2026-11-24-attention-task/discovery/task-evidence.json),
with checkpoint, preprocessing and file-hash checks; it is not duplicated here.

[Index](index.json) contains two deterministic compressed reports with every
per-layer source count and raw/normalized integer-width histogram.
[Evidence](evidence.json) binds ten attachments: descriptor containers, execution
logs, exact bounded commands, independent audit, the first over-strict audit
failure and its original auditor. Immutable local attachments use hardlinks.
Total capsule size is approximately 1.77 MB; no model weights, image copies or
individual partial tensors are retained.

The independent NumPy audit recomputes task metrics/votes and checks source
Git blobs, full matrix/attention geometry and count arithmetic. All 34,560 shared
pilot-prefix FP32 descriptor values match the full run exactly. FP64 gallery
cosines differ by approximately 1e-15 when the evaluator batch changes; the
corrected audit uses 1e-12 tolerance for those similarities only. The original
failed assertion is retained rather than labeled a numerical-model failure.
This audit does not replay every hidden activation or reconstruct the W8 bank.

At source `623b7e32f63f984e3e2afef1741fede2b65b9737`, with the recorded cached
checkpoint, dataset and gallery already present:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_integer_feature_task.py --limit-queries 10 --output results/dinov3-integer-feature-pilot-20261206
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_integer_feature_task.py --output results/dinov3-integer-feature-first100-20261206
```

The recorded launches additionally enforce `MemoryMax=1800M`, no swap and two
CPU cores. The public auditor is `scripts/audit_integer_feature_task.py`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_integer_feature_task.py results/dinov3-integer-feature-pilot-20261206 results/dinov3-integer-feature-first100-20261206
```

Existing output directories must not be overwritten. These are exploratory
allocations, not untouched holdouts. Raw-dot payloads are hypothetical integer
storage inventories; target output remains 128 FP32 scalars and no hardware
energy, latency or native four-bit throughput is measured.
