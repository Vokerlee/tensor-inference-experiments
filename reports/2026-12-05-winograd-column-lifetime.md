# Column-streamed F2 inverse: bounded state with explicit competing schedules

The ordered-K producer-code outputs can be reproduced without materializing
all16 transform-coordinate products at once. All48 frozen operators reproduce
their earlier normalized-producer FP32 outputs bit for bit. Smaller floating
transform workspaces also fit through microbatching, with an explicit reuse
tradeoff. Storage fit alone therefore does not select an integer frontend or
establish a new algorithm.

## Executed numerical order

For each N128 panel, loop transform column, K256 group, then transform row.
Each coordinate retains its original K accumulation order. Four coordinate
products form one column; the fixed vertical inverse produces two values per
output. After all four columns, the horizontal inverse follows. This is fixed
add/subtract processing, not a second general receiving multiplication for a
controller. The reference code uses small fixed matrix expressions to verify
the declared association against the earlier backend.

All4320 scaled/integer coordinate-product records and4521984 final FP32 values
are checked. These are the same48 SANA operators and two captured inputs used
by the [producer-code study](2026-12-05-producer-exact-winograd.md), not additional
neural networks or new complete trajectories. Source8383ca65 repeats every
numerical record from sourcea5586b09 while expanding the storage alternatives.
This replay shares the previously independently audited encoders; it is not
another independent quantizer validation.

## Conservative storage, separate from numerical execution

A hypothetical adjacent cohort contains a rectangle of4x4-output regions.
Its source halo, channel padding, producer scale metadata, common-window
references, reserved weight arena, prepared weight scales, four first-stage
source rows and a ready coefficient are charged separately. The source remains
resident across N panels. The weight arena reserves all K groups of one plane;
active contexts still change as planes/groups change. Reserved arena capacity
does not imply free programming or simultaneous residency of all16 planes.

Result reservation includes eight vertical-value planes, four current-column
planes and two digit/retirement scratch planes. Final output is a sink, with
traffic/cadence still required; it is not an unlimited free local buffer.
These are conservative reservations for one loop nest, not minimum capacities
or a model of the Python process's allocation peak. Caller scratch can increase
both operand and result requirements.

Three representation options use producer INT8 with INT16 intermediates, the
same producer codes with FP32 intermediates, or raw BF16 with FP32 intermediates.
Only the normalized-producer numerical route was replayed here; raw-source
storage rows are not new accuracy/execution results. Hypothetical adjacent
cohorts are not the spatial arrangement of the sampled frozen regions.

Two stronger analytical schedules reduce transform rows per batch. Reusing the
first-stage values across all four transform rows requires more weight-context
changes as microbatches alternate planes. Holding a plane context and repeating
the first stage instead increases source transform additions from32 to48 per
window/channel and source value reads from32 to64. These are logical actions,
not physical SRAM transactions or cycles. Their feeder programs are not executed
by this replay. A different loop nest/cache could improve either alternative;
no optimality or unavoidable lower bound is claimed.

For a hypothetical8x8-region cohort with1024 input/output channels:

| Producer-code frontend | Transform batch | Argument reservation | Result reservation | Weight-context events | Additions relative to full reuse |
|---|---:|---:|---:|---:|---:|
| INT16 intermediates, full reuse | 256 windows | 1992768 B | 1835008 B | 512 | 1 |
| FP32 intermediates, full reuse | 256 windows | 2648128 B | 1835008 B | 512 | 1 |
| FP32, microbatch reuse | 64 windows | 1665088 B | 1638400 B | 2048 | 1 |
| FP32, recompute first stage | 64 windows | 1534016 B | 1638400 B | 512 | 1.5 |

Thus a capacity between the first two full-reuse points does not make the
floating frontend infeasible: it can trade setup or local arithmetic/reads
for scratch. Conversely, integer intermediates may retain reuse with less
scratch, which needs actual cost measurement. Both receive the same compact
producer source; its storage benefit is not uniquely an integer-transform gain.
All360 reservations, including raw-source and less favorable cases, are retained.

## Verification and next gate

Six affected tests cover storage components, explicit reuse penalties, invalid
products, exact K ordering, K/N tails, bias and all-zero data. The expanded
bounded CPU job peaks at818040KiB RSS. Complete reports, partial fingerprints,
logs and commands are in the [capsule](statistics/2026-12-05-winograd-column-lifetime/README.md).
No additional model or encoded output dataset is downloaded/stored.

Source production, residual/fanout lifetimes, memory ports, observer throughput,
packing, weight transfer/programming, zero-row delivery and final output cadence
remain required. These data do not establish energy, physical timing, area,
whole-layer scheduling or final-network quality. Known streaming inverse
processing is a comparator, not itself the claimed research contribution.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_winograd_column_lifetime.py \
  --producer results/producer-exact-winograd-v3-20261205/report.json \
  --output results/winograd-column-replay
```
