# Producer-coded Winograd can emit exact digit rows with constant vector state

The existing source representation now has a bounded coordinate-row producer.
It preserves every old normalized code/exponent on the48 frozen SANA decoder
cases while avoiding an M-row transformed-code cache. This is a state/arithmetic
control for the joint comparison, not a new codec or a measured energy saving.

## Current-row preparation

Inputs are the already quantized symmetric pixel128 source grid and its exponent
headers. For each F2 window and current K group, choose the same common exponent
as before: ignore empty producer cells, retain at most six left-shift bits and
round smaller cells with signed ties-to-even rescaling. The existing header has
no explicit empty-cell flag; a declared scan of16*K live source values and
16*ceil(K/128) exponent cells per window is charged. The common exponent is cached
in a separate2*M-byte table. It depends only on the current window's source.

For one fixed transform coordinate, two K-element INT16 scratch vectors hold
the aligned horizontal pairs. Their signed combination gives the F2 coefficient,
whose magnitude is at most32512 under the existing headroom contract. A current
row's integer-OR/trailing-zero reduction removes only common exact powers of two.
Balanced radix256 then emits two reused K-element INT8 digit vectors, a presence
mask and an INT16 exponent. Borrowed read-only digit views must be consumed before
advancing; inactive K256 lanes require explicit zero supply by the backend.

At K256, scratch is1024B and digit storage512B, independent of M. These are not
whole-backend bounds. The common-header table, source-grid metadata, source
ownership, downstream exponent FIFO, two-bit-per-row return masks,
[paired output register](2026-12-06-radix-pair-retirement.md) and six-plane inverse
collector remain additional. Physical gathers and pipeline service are unproved.
A zero-sentinel header could avoid some source scans but is a separate format
change, not a property silently assumed here.

Across all16 coordinates the rematerialized graph performs48 transform additions
and64 aligned source-value reads per window/channel, in addition to the common
header scan. Alignment, reductions, trailing-zero detection, splitting and source
encoding also cost work. Integer rather than FP32 arithmetic may change their
prices, but counts and storage widths alone do not measure that energy.

## Complete matched replay

All17,891,328 normalized codes and their exponents match the original
`exact-producer-trim` identities. All1,216 coordinate checks across76 K groups
pass. Current source-grid codes and headers also match the original producer
identities. The run loads only existing activation patches, without model weights,
new products or neural outputs. The source quantizer is the old implementation,
not a newly calibrated network policy.

Presence histograms over77,824 sampled coordinate rows contain11,648 zero rows,
33,579 low-only rows, no high-only rows and32,597 two-part rows. Including the
actual output-panel counts gives350,313 digit vectors, exactly the sum of the
old172,771 and177,542 capture counts. These sampled masks do not establish
full-image sparsity rates or justify extrapolating them to every full-layer tile.
No observed digit work is eliminated by the streaming implementation itself.

The [complete evidence](statistics/2026-12-06-producer-coordinate-stream/README.md)
retains per-coordinate fingerprints, masks' histograms, state/work counters,
parent/source hashes and successful bounded execution logs. A prior preflight
rejected a whole-file helper hash after the historical `prepare_grid` extraction.
The correction records old/current hashes and retains strict encoder and
per-code/exponent checks; no failed numerical campaign is hidden or replaced.
Eight focused tests cover old full-array oracles, rounding, input immutability,
zero/padding cases, borrowed buffers and provenance rejection.

## What this permits next

Compare finite producer storage against the
[joint raw schedules](2026-12-06-joint-raw-schedules.md) and bounded transformed-code
materialization. Give every representation its own legal source, weight and
result lifetimes. Producer codes halve nominal BF16 source bytes but introduce
headers, alignment and potentially a second digit dot; raw streaming also avoids
an M-row cache. Source footprint alone is therefore not a sufficient advantage.
Full-network quality and final energy remain separate gates for a selected
algorithm, rather than consequences of this exact-code handoff.

At clean publicff698eb3 with the historical source chain available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_producer_coordinate_stream.py --source results/producer-exact-winograd-v3-20261205/report.json --output results/producer-coordinate-stream-20261206
```
