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
