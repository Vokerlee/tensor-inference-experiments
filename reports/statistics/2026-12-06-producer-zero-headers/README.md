# Zero-aware producer header evidence

[Index](index.json) preserves three completed reports: one-operator pilot,
48-operator receiving replay, and independent source/common-grid audit.
[Evidence](evidence.json) binds eight byte-exact attachments: commands and logs
for each campaign plus the initial exploratory screen and its script.
The capsule is approximately 1 MB; source tensors, weights and output arrays
are hash-bound existing inputs rather than duplicated here.

The full replay retains all 4,521,984 final FP32 words, 4320 integer/scaled leaves
and 350,313 actual receiving products. Only common-header acquisition changes:
65,536,000 code examinations become zero, while 524,288 metadata-cell
examinations remain. These are software work counters, not physical SRAM
transactions, device cycles or energy measurements.

The audit independently reconstructs source codes, exponents, empty cells and
common grids. It calls the metadata-only selector as the system under test;
receiving-product identities are checked against the bound old replay, not
independently recomputed. It finds 3084 empty cells among 79,488, and 90 of 4864
common headers differ if ordinary empty-cell E=0 is treated as active. The
initial exploratory screen has no committed-script provenance; its script is
retained honestly, and the later committed audit reproduces its main result.

With the hash-bound preceding reports, captured patches and cached weights
present, use public source `ac22a0ce3e7bc4510d6283d636bf48f90606b6b1`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_producer_online_receiver.py --source results/producer-stripe-receiver-20261205/report.json --stream-proof results/producer-coordinate-stream-20261206/report.json --zero-aware-headers --reference-composition results/producer-online-receiver-full48-20261206/report.json --output results/producer-zero-header-full48-20261206
```

Run the audit at public source `76c4aa9d2bcedbb505b21ec15f4f778c654a8243`:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_producer_zero_headers.py --source results/producer-zero-header-full48-20261206/report.json --output results/producer-zero-header-audit-20261206
```

Use fresh destinations. The audit originally ran from clean development commit
`766849b8edb64c25aea6b6c82e10bd059a0a7497`; the published audit and dependencies
are byte-identical. Saved commands cap memory at 1800 MB for receiving probes,
1000 MB for audit, no swap, and two CPU cores. Twenty-three affected tests pass.
The proposed I16 ZERO format has no implemented physical serializer, SRAM
placement or port schedule. See the [experiment report](../../2026-12-06-producer-zero-headers.md).
