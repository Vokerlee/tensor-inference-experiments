# Tagged HIGH-before-LOW schedules and real-weight values

[index.json](index.json) binds two complete statistical reports from clean
source revision `e08934ac`. All source revisions remain on `origin/dev`.
No activation, native weight or output tensors are duplicated. The
[interpretation](../../2026-12-07-tagged-high-stream.md) distinguishes packet
reductions from source/RESULT-limited completion and physical energy.

## Evidence scope

The schedule report audits960 fixed-weight M128 contexts from the twelve
[existing receiver inputs](../2026-12-07-high-fifo-receiver/README.md).
Twenty-four scenarios vary source periods1/2/4, array latencies128/256,
retirement delays3/4 and shared1RW/separate1R1W RESULT ports. Join initiation
interval is1; noninitial K groups read their old FP32 partial. An even base
retirement delay receives one counted pipeline stage in the shared-port case.
Every event calendar verifies source readiness, ordered tags, correct HIGH
operand selection and conflict-free output-partial transactions.

Both direct and exact-reference controls issue HIGH before LOW and avoid
intermediate-product SRAM FIFOs. Source rows still need retention; the
period1 profiles reserve up to65 ready rows, or33,280 raw bytes. This is not
a free producer or cache. The descriptor, source-history and fixed vector
pipeline reservations are explicit in the implementation; they are not
synthesized register area or proven ARG layouts.

The numerical report replays both controls on all native256 rows/fullK of
the same twelve inputs, firstN128 output panel only. All31,457,280 integer
word comparisons and786,432 final FP32 word comparisons match the previously
verified receiver. These counts include the two controls; unique coverage is
15,728,640 integer and393,216 final FP32 words. Seven in-flight rows suffice
in the tested seven-slot retirement pipeline. Later HIGH overwrites do not
alter a LOW value that already sampled its operands.

Six selected weight panels and bias slices are newly read/hashed against the
parent's block identities. The earlier complete weight hashes remain parent
provenance; this run does not repeat those full scans. Parameter payload read
is15,730,176 bytes, at most4MiB per raw block. No full-model quality result,
quantized generator run, sparse-seed schedule or physical energy is measured.

## Reproduction

Use the existing pinned checkpoint, native parent, prompt/capture provenance
and receiver report; commands do not download models. Fresh output directories
and explicit process/disk guards are required.

```sh
.venv/bin/python scripts/probe_tagged_stream_schedule.py \
    --receiver results/high-fifo-real-receiver-20261207/report.json \
    --output results/fresh-tagged-stream-schedules
.venv/bin/python scripts/probe_tagged_stream_receiver.py \
    --receiver results/high-fifo-real-receiver-20261207/report.json \
    --native-parent results/ltx-portable-native-projections-v2-20261202 \
    --output results/fresh-tagged-stream-values
```

The schedule's per-context arrays use `context_columns` from its JSON. All
cases are retained, including near-zero completion benefit. Slot counts are
conditional units and isolated contexts drain independently; sums are not an
optimal cross-context execution time. Source period1 requires separately
justified prepared/replayed data; fresh K256 BF16 takes two256B source beats.
The array/retirement latencies are illustrative sensitivities, not a measured
chip pipeline. The array still emits128FP32 scalars.

## Resources and tests

[Resources](resources.json) and actual [logs](logs/) preserve both successful
campaigns and205 passing combined tests. The numerical and scheduling probes
use200MiB/no swap/one CPU and a live2.5GiB Windows-host disk guard. Their
respective process high-water marks are131,492KiB and76,584KiB, with no cap,
OOM or kill events in their successful profiles.

The first combined test attempt was intentionally stopped after discovering
that PyTorch imports were reclaiming against the200MiB cap. This was not a
completed test result. The subsequent3GiB/no-swap/two-CPU run, guarded by live
4GiB Windows space, passed205 tests with peak cgroup memory970,567,680 bytes
and no cap/OOM events. No CUDA execution or CUDA-based target timing was used.
