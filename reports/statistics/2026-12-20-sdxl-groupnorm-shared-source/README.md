# Does sharing the shortcut source pay for reconstructing SDXL GroupNorm?

The [SANA control](../2026-12-20-sana-qkv-stat-rematerialization/README.md)
saves eight bytes of LayerNorm state per row and reconstructs the
normalized argument from an exact retained residual. The paid
reconstruction loses to a static plan that stores normalized rows.
Test how that decision changes with the address ownership, spatial
statistics and overlapping convolution windows of an SDXL decoder block.

## Graph and comparison

Recover the input, output and reader lists of both GroupNorm nodes,
Conv1, Conv2, the projected shortcut and the final add from the
[shape-only trace](../2026-12-01-decoder-source-consumers/README.md).
Distinguish a shortcut reading the same complete raw allocation
from a shortcut reading another tensor with compatible geometry.
The trace includes operator options and storage origins. It contains
no native activations, coefficients or numeric publication times.

Reuse the 32×32 interior tile of the
[SDXL layer calendar](../2026-12-20-sdxl-shortcut-layer-calendar/README.md).
Its cut begins after the first GroupNorm statistics. Load one BF16
halo, account for packing and matrix, vector,
argument, result and DMA service. In the proposed placement keep the
raw halo through Conv1. Store the 32 pairs of FP32 statistics and
deliver each BF16 GroupNorm and SiLU result to the LHS batch on demand.
Apply the same elementwise operations and BF16 casts; source values
and full-spatial statistics must be unchanged. The replay models
this contract and does not check it against native output bits.
After Conv1 the shortcut uses its raw interior, and the complete
halo can be released. Then continue through the existing GroupNorm2
and residual output. The shortcut keeps or spills its projection
under the same local quota as the parent.

Charge the same per-value GroupNorm and SiLU work as the parent
calendar, once per use in the streamed lowering, and stats read
service when the batch needs a different channel-group range.
Give the route an optimistic fused raw-to-vector-to-matrix latch,
with no additional normalized LHS write/read. Also test a normal
staged argument path and a free-arithmetic ceiling with the same
source, stats and graph. The raw LHS read uses the old aggregate
argument convention. Physical bank conflicts would require an
additional check. Compare with all archived static placements at
the same budgets and the new stronger shortcut-first schedule,
which releases the raw shortcut obligation and normalizes in place. Add a coupled-port control that locks both
vector and argument service through each reconstruction. It tests
whether the modeled gain requires separate service at that boundary.
A separate-array one-time normalization must count both complete
halos if both stay live. The first output is the modeled residual
of this tile. The fixed arithmetic and tile traversal do not
establish a lower bound for arbitrary convolution reorderings.

## Results

The shape trace gives GroupNorm1 and the projected shortcut exactly
the same input (storage 160). The subsequent GroupNorm2 exclusively
reads Conv1's output (storage 167). The projected shortcut reads the
first address before the final add, which consumes the projection
rather than the original. Thus the raw bytes are available for the
first reconstruction only until that reader has captured them, unless
the chosen plan explicitly delays it. They cannot reconstruct
GroupNorm2. In the modeled tile, a raw halo and a full normalized
copy together require 2,367,488 B before staging. The 2 MiB argument
quota excludes that layout for the 512-channel cut.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50643246630)
reproduces all six archived winner digests and keeps the initialization
in the same first-GroupNorm statistics state. All four previous
candidate records and their control digests also match the
[initial comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50643144027).
These are completion times in model ticks.

| DMA B/tick | Persistent quota | Best archived static | Shortcut first | Fused reconstruction | Staged reconstruction | Coupled vector/argument |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 KiB | 658,576 | 658,576 | 653,920 | 657,632 | 666,465 |
| 32 | 512 KiB | 658,552 | 658,576 | 644,448 | 648,416 | 656,609 |
| 128 | 128 KiB | 550,928 | 553,360 | 538,721 | 542,817 | 551,684 |
| 128 | 512 KiB | 553,360 | 553,360 | 537,697 | 541,793 | 550,660 |

The table shows the shared shortcut-port profiles. The two
archived 32 B/tick comparisons with a dedicated shortcut reader give
the same completions. The best fused improvement is 15,663 ticks
(2.83%). Staged reconstruction improves all profiles, including a
margin of only 944 ticks at 32 B/tick and 128 KiB. When every vector
reconstruction also holds the argument port, the 128 KiB cases
select the earlier static plan. At 512 KiB the improvement shrinks
to 1,943 and 2,700 ticks. The quota counts only the persistent
shortcut projection. Model peaks include the other reservations.

The spatially overlapping lowering and two output weight panels
reconstruct 9,437,184 values, charging 221,184 vector ticks for
GroupNorm1 and SiLU. A single halo normalization charges only
13,872 ticks. In the separate-port fused calendar the extra
vector service fits within the modeled pipeline and making
that service free leaves the measured completion unchanged.
At 32 B/tick, no dedicated reader and 512 KiB, the fused
first phase reaches the GroupNorm2 boundary at 426,032 ticks
and completes the tile in 644,448 instead of 658,552 ticks.
The improvement comes with the changed placement and issue
order, so it cannot be attributed to reduced vector work.

This identifies a candidate for an addressable feeder with
separate vector and argument service and adequate persistent
shortcut capacity. The 128 KiB cases demonstrate why common raw
ownership and a small statistics table are insufficient selection
criteria. The results are conditional on the original aggregate
LHS access rates, unchanged finite arithmetic, preavailable spatial
statistics and one interior tile. The archive cannot verify native
GroupNorm publication, the normalized BF16 words or whole-map
timing across the spatial barrier.

Reproduce with
`python3 scripts/sdxl_groupnorm_shared_source.py --output result.json`.
