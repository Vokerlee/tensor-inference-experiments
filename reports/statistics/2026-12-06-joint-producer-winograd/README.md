# Composed producer Winograd and charged schedules

[Index](index.json) preserves four completed reports: one-operator pilot,
48-operator composition replay, 384 schedule profiles and independent audit of
all 732 reported frontier points. [Evidence](evidence.json) binds ten attachments:
bounded commands/logs and the example-selection data/script. Immutable local
attachments are hardlinked. Approximately 1.17 MB contains no new model,
source-tensor or full output copies.

Composition compares every source/dot/scaled-output identity and all 4,521,984
final FP32 words to the old producer column-scatter evidence. It does not assert
identity with late inversion. The schedule audit imports neither enumerator nor
cache miss formulas. These inventories do not establish clocks, physical bank
transactions, energy or complete-network quality.

With hash-bound old reports/inputs and cached weights already present, run at
source `15815df75fda2cedd2786f37aa19878e1fc08748`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_producer_online_receiver.py --source results/producer-stripe-receiver-20261205/report.json --stream-proof results/producer-coordinate-stream-20261206/report.json --output results/producer-online-receiver-full48-20261206
```

At source `3fd7e03ddbe4acd648d06d681e8f4b8dd345cede`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_joint_producer_winograd.py --raw-schedules results/joint-raw-schedules-20261206/report.json --composition-proof results/producer-online-receiver-full48-20261206/report.json --output results/joint-producer-schedules-20261206
```

At source `c96b194b13906b6e3b3792d0b3583e0181734897`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_joint_producer_winograd.py --source results/joint-producer-schedules-20261206/report.json --output results/joint-producer-schedules-audit-20261206
```

Use fresh destinations. Recorded commands additionally cap memory at
`MemoryMax=1800M` for probes, `1000M` for audit, no swap and two CPU cores.
The saved `selected-comparisons.py` recomputes examples from completed reports.
Its rule minimizes context actions, then source bytes, then backing weight bytes;
it does not select an energy optimum. Full alternatives remain available.
Sample digit sparsity is not extrapolated to complete-layer shapes.
