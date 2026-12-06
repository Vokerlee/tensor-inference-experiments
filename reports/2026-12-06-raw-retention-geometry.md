# Raw-cache retention needs whole-layer geometry and a result-buffer control

The verified local INT8 column cache makes raw-source retention a stronger
comparison than a full FP32 first-stage plane. Enumerating all uniform rectangular
F2 cohort sizes on the 24 frozen SANA decoder shapes gives feasible conditional
N-outer plans under separate 2 MiB argument/result budgets. Both old captures
have identical layer shapes; no new numerical output is measured.

Each cohort retains compact BF16 source once across output panels. It rebuilds
transform/code columns for each N128 panel. The model includes valid image-boundary
crops, repeated halo reads, one padded K256/N128 weight bank, scales, control
reserves and a conservative twelve-plane result arena. Alternative im2col
placements reserve zero or 128 KiB from arguments. Neither proves physical bank
mapping, DMA overlap or full graph residency.

## Selected points and their limits

The first Pareto point minimizes padded weight-context count, then source bytes.
This is a geometry choice available from shapes, not a learned activation policy.

| H x W, C -> O | Tile in F2 windows | Cohorts | Logical source MiB | Padded context payload MiB |
|---|---:|---:|---:|---:|
| 32 x 32, 32 -> 1024 | 16 x 16 | 1 | 0.06 | 4.06 |
| 64 x 64, 1024 -> 1024 | 11 x 16 | 6 | 8.77 | 97.50 |
| 128 x 128, 1024 -> 512 | 11 x 16 | 24 | 36.12 | 195.00 |
| 256 x 256, 512 -> 512 | 13 x 26 | 50 | 70.64 | 203.12 |
| 512 x 512, 256 -> 256 | 13 x 26 | 200 | 142.33 | 203.12 |
| 1024 x 1024, 128 -> 128 | 9 x 37 | 798 | 291.21 | 405.23 |

The selected cohort counts match across the two line-buffer placements in all
24 cases. This does not make placement irrelevant: feasible reservations and
other frontier points can differ. These counts describe the declared dense,
one-current-weight-bank schedule, not unavoidable traffic, zero-skipped products,
context programming time or energy. Other loop orders and retained weight banks
can change the tradeoff.

## What must be strengthened next

The conservative result arena costs 12 * M * 128 * 4 + 4096 bytes for M windows.
It limits cohorts even when the argument cache has ample room. A known online
inverse can potentially retire each FP32 output vector into two vertical partial
planes plus four spatial planes. Implement and verify its exact FP32 order and
buffer dependencies before using a six-plane capacity. The improvement must be
applied to every source format; it is not evidence for a new quantizer.

The simple full-input BF16 + full-output FP32 + all padded transformed weights
arrangement exceeds 64 MiB in 22 of 24 shapes. This only rules out that particular
simultaneous arrangement. Streaming, earlier output conversion, fusion or spills
may fit; their costs and the complete DAG's other live tensors remain unpriced.
An isolated argument/result fit therefore cannot establish a full-layer on-chip
schedule. Existing graph-lifetime and lossless-retention work must be checked
before designing another interlayer codec.

## Evidence and reproduction

The [complete geometry capsule](statistics/2026-12-06-raw-retention-geometry/README.md)
retains all Pareto points and reservations, input/capture hashes and successful
bounded process state. Three model tests check boundary source unions including
odd extents, per-cohort byte bounds, disjoint aligned arenas and capacity changes.
All 22 affected frontend/cache/geometry tests pass. No checkpoint is loaded.

At clean public source 8f77d196 with the old report chain present:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_raw_winograd_retention.py --source results/raw-winograd-frontends-20261206/report.json --output results/raw-retention-geometry-20261206
```

Use a fresh destination and recorded limits. This conditional frontier is a
strong-baseline check and a guide to the next implementation, not target energy.
