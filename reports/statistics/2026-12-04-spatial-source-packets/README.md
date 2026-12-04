# Spatial source packets: wire evidence and independent audit

Two complete JSON reports, one actual packet/fine-code NPZ and both logs retain
the format experiment. Immutable raw/archived attachments share local storage.
Parent native224 and full100-model evidence remain in the existing
[spatial-precision capsule](../2026-12-04-spatial-precision/README.md), without
copying their arrays here. The [format/cost report](../../2026-12-04-spatial-source-packets.md)
distinguishes actual wire validation from full-model mode-only accounting.

The producer/profiler executed clean public source
`bee906ee41c9ced7a30f46842b3d32a352ad2174`; the independent auditor executed
`fddd4ae785c1d9a7646e632163cd2deb4e945fcc`. Reports preserve their source hashes,
parent paths/hashes, arrays and all9000 per-call ledgers. The native source is
the existing28x28x768 receiver, not new model weights or an additional task run.

After restoring both capsules into the experiment checkout at their indexed
paths, reproduce into unused directories:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_source_packets.py --capture results/spatial-native224-20261204/report.json --campaign results/spatial-vision100-20261204/report.json --output results/spatial-packets-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_source_packets.py --evidence results/spatial-packets-replay/report.json --output results/spatial-packets-replay-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-source-packets
```

The independent auditor does not import the packet encoder or profiler. It
decodes533,760 retained signed codes directly from wire bits, checks current
fine-code remapping/exponents, reconstructs all602,112 source coefficients and
recounts9000 saved-mode/geometry records. Nonzero coefficients preserve FP32
bits.37,940 negative-zero signs disappear; neither the arrays nor report claim
whole-tensor byte identity. Exact wire/rounding/tail tests passed, with separate
literal-wire, corruption, zero-sign and dtype-guard audit tests.

Both services used bounded offline CPU execution, two cores, MemoryMax900MiB,
MemoryHigh700MiB, MemorySwapMax0. No GPU, checkpoint/image download, packed
full-network rerun, independent source-statistic rerun, target cycle estimate
or hardware energy measurement occurred.
