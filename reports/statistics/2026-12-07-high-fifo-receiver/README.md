# Real-weight exact HIGH references and return-port demand

[index.json](index.json) binds two complete statistical reports. The receiver
covers twelve existing native operands, all256 rows/fullK and the firstN128
output panel. The ledger contains96 return-port/metadata/width scenarios.
No activation, native weight or output tensors are copied into this capsule.
See the [interpretation](../../2026-12-07-high-fifo-receiver.md) for proof scope
and the stronger streaming baseline still to implement.

## Numerical evidence

All15,728,640 unique K-group integer output words match an independent dense
integer oracle. Four direct thresholds and their reference variants yield
125,829,120 exact integer comparisons and bitwise-identical source-scaled,
weight-scaled and final FP32 values. There are393,216 unique final output words.
The source covers31,457,280 activation values; independent range/code arithmetic
also matches. Each variant preserves its source/weight quantizer and FP32
retirement order. No decision matrix product is introduced.

Six full selected native weight identities match historical provenance.
Only the selected bias slices are newly read/hashed; no refreshed whole-bias
or shard-payload identity is asserted. The FP64 local reference uses the same
original BF16 source/weights and those bias slices. Its local error includes
both source and weight quantization; it is not generated-video/task accuracy.

## Sources and reproduction

The numerical run uses clean revision `82e8e325`; return demand uses `c592e9d2`.
Formatting revision `e92914b7` preserves the earlier source ASTs exactly.
Original revisions remain on `origin/dev`. Use existing inputs from the
[consecutive-source capsule](../2026-12-07-contiguous-high-state/README.md),
[service frontier](../2026-12-07-high-service-frontier/README.md) and original
native projection/weight provenance. The pinned checkpoint must already be
available locally; these commands perform no downloads.

```sh
.venv/bin/python scripts/probe_high_fifo_receiver.py \
    --capture results/ltx-contiguous-block0-20261207 results/ltx-contiguous-depth-20261207 \
    --native-parent results/ltx-portable-native-projections-v2-20261202 \
    --weight-provenance results/ltx-portable-projection-probe-20261202/report.json \
    --weight-capture reports/statistics/2026-12-02-ltx-causal-projection-risk/ltx-native-main-projections-20261202/report.json.gz \
    --reference-service results/high-reference-limit0-20261207 results/high-reference-limit1-20261207 results/high-reference-limit2-20261207 results/high-reference-limit4-20261207 \
    --output results/fresh-high-fifo-receiver
.venv/bin/python scripts/fifo_return_demand.py \
    --source results/fresh-high-fifo-receiver/report.json \
    --output results/fresh-high-return-demand
```

Use fresh destinations and explicit process/disk guards. The ledger is a
declared store-all volume/service-floor calculation, not a feasible hardware
schedule. Independent FIFO ports, a retained operand register, inline metadata
and coalescing cannot be assumed free. Narrow aligned payloads retain the same
512-byte transaction count, and array egress remains128FP32 scalars.

## Resources

[Resources](resources.json) and actual [logs](logs/) retain successful evidence
and178 passing combined tests. Numerical/ledger runs use200MiB, no swap, one
CPU and a live2.5GiB Windows-host disk guard. The receiver reads at most4MiB
raw BF16 weight payload per block; decoded FP32 data and other working arrays
also consume memory. Its process high-water mark is183,664KiB. Cgroup cache
reclaim reaches the cap during weight scanning, with no OOM or kills. The
combined Torch-importing tests use3GiB/no swap and a live4GiB guard. No CUDA
timing, model execution, new models or new native activation capture is used.
