# Full receiver geometry changes the accumulator comparison

Argument-memory retention and internal array-weight reuse are distinct. A
weight block can avoid a backing fetch while still being programmed repeatedly
into a single-context weight-stationary array. Separating these edges changes
the comparison between large SRAM tiles and small dedicated accumulators.

## Observed geometry and counterfactual mapping

The exact native capture referenced by the earlier integer-arithmetic study
records 288 receiver calls across 48 LTX blocks at three denoising steps. Its
full input shapes are (2,7392,4096) and (2,7392,16384), with output
(2,7392,4096). Flattening the leading dimensions gives M=14784; handling one
leading batch element gives M=7392. The numerical codec studies use four
selected rows in 12 of these calls. Full shapes do not establish full-row
exception frequencies or quantization quality.

This profile evaluates hypothetical INT8 operands with K256/N128 blocks and
POT headers, rather than rerunning the native BF16 generation. It assumes
N-panel outer, then row tile, then ascending K groups, and one active RHS
context inside a weight-stationary array. Every K-group switch programs that
context. A one-K-group operation may retain the same context across row
tiles. Different matrix organizations require a different model.

Two illustrative 2 MiB budgets separately limit result state and argument
storage. Raw FP32 state holds 4096 rows per N128 panel. The previously
implemented pooled representation holds 5280, with secondary storage charged
separately. A dedicated 128-row accumulator adds 64 KiB of state. Codec staging,
dedicated-state ports, tags and physical implementation costs are not absorbed
into an unexplained free budget.

## Replacement controls and verification

All 384 cases vary placement, LHS staging, scale-header location and cold/LRU/
permanent-pin/MIN replacement. Physical-slot replay checks all cache hits and
evictions against capacity. MIN matches an independent dynamic-programming
optimum on every seven-reference trace over three operands, at four capacities.
It is a known future-reference miss bound, not a new inference algorithm.
The future RHS sequence follows the specified loop; no future activation
values or model-calibration samples are used.

Permanent pinning leaves a streaming slot; it can be weaker than replacement
that changes retained groups. LRU can also thrash on a cyclic reference stream.
Neither policy should silently stand in for the best allowed reuse.

## Separate memory edges

The following inventory uses flattened M=14784, 128-row LHS staging, operand
headers inside argument memory, and MIN. MiB means 2^20 bytes. Values concern
one receiving projection, not a complete network request.

| Receiver / state | Row tiles | Backing → arguments, RHS MiB | Arguments → array programming, RHS MiB | Raw FP32 feedback inventory MiB |
|---|---:|---:|---:|---:|
| Attention output, raw local | 4 | 16 | 64 | 6930 |
| Attention output, pooled local | 3 | 16 | 48 | 6930 |
| Attention output, dedicated 128 rows | 116 | 16 | 1856 | 6930 |
| FFN output, raw local | 4 | 70 | 256 | 29106 |
| FFN output, pooled local | 3 | 68 | 192 | 29106 |
| FFN output, dedicated 128 rows | 116 | 296 | 7424 | 29106 |

The last column is a shared *raw-format reference*. Dedicated placement moves
those accesses to the dedicated accumulator rather than result SRAM; it does
not remove accumulator access energy. For pooled placement, all-compact data
uses three quarters of this reference, whereas all-raw data across both tiers
returns to the reference plus control/allocator overhead. Actual full-row
mode coverage is unknown. The earlier four-row statistics are not extrapolated.

Both large-tile attention mappings fetch RHS from backing only once because
all groups fit in argument memory. The pooled layout still reduces internal
array programming by 25% under this mapping. Small dedicated tiles avoid
result-SRAM feedback but increase internal programming substantially. Their
extra state and access cost must also be included.

For FFN output, a permanent-pin baseline fetches 73 MiB with raw tiles and
70 MiB with pooled tiles. MIN strengthens those to 70 and 68 MiB. Comparing
pooled/pinned against raw/MIN would therefore show no backing-load improvement;
comparing both with MIN shows 2.857%. Replacement and representation need
separate ablations. The 25% internal-programming reduction is a different edge.

These are logical payload inventories. Backing is a higher memory tier, not
necessarily off-chip DRAM. LHS traffic, scale headers, final output inventory,
MAC/add/rescale counts and storage reservations are separately retained in
the machine-readable report. The K order and MAC count remain fixed.

## What remains necessary to choose an implementation

Byte counts alone do not rank these plans. A hardware comparison needs the
energy and throughput of backing-to-argument transfers, argument reads and
array programming, result-SRAM and dedicated-accumulator accesses, metadata
and codec logic. Programming overlap, port conflicts, array fill/drain and
ISA support also matter. MIN requires control support; its bound does not
prove that support is cheap. No cycle or energy result is inferred here.

Increasing effective psum capacity to change tiling is already part of
[HBQ](https://arxiv.org/html/2609.00450v1). Mapping and storage-action analysis
are established in [Timeloop](https://ysshao.github.io/assets/papers/ispass_2019.pdf).
The present contribution is a checked comparison for a specified contract;
the ledger alone is not claimed as a new scheduling or quantization algorithm.

[Capture metadata, profile and all operand traces](statistics/2026-12-04-full-receiver-residency/README.md)
are preserved. Reproduction requires no model weights, new inference or GPU.
