# Compact source cache and eight-plane late-inverse verification

[index.json](index.json) preserves three reports: one-operator smoke,
twelve-operator receiving proof and saved-statistics audit.
[evidence.json](evidence.json) binds sixteen source/log/audit attachments.
No checkpoint, new neural output or intermediate tensor copies are archived.

Canonical executed source: `7fab8c0f73f8850a3d2bc4a8278df7b92ecede90`.
All6,291,456 source codes and24,576 scale/center rows retain their prior
identities. All1,572,864 receiving output words, work and metrics match the
earlier unchanged-quantizer late-inverse control. Independent FP64 dot checks
cover12,582,912 integer partial-product values. Twenty-nine focused tests pass.

Peak probe RSS is93,168KiB under200MiB/no swap/one CPU. The saved audit checks
eleven historical source Git blobs, input hashes, source/output identities,
disjoint capacity reservations and count formulas. It does not independently
rerun those outputs. Physical scratch, banks, ports and target energy remain
outside the proof. See the [interpretation](../../2026-12-07-compact-source-streaming-inverse.md).

With original inputs and the pinned checkpoint restored:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_streaming_f2_receiver.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --im2col-reserve-bytes 524288 \
    --output results/fresh-compact-source-streaming-inverse
```

The512KiB extra reservation is an explicit scenario, not an asserted im2col
buffer size for the device. Use an external memory/no-swap limit. The attached
audit accepts `--repository`, `--source` and a fresh `--output`. Complete result
directories and attached source snapshots are immutable.
