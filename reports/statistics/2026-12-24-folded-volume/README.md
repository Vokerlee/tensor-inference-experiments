# Which data-dependent saving survives the return path?

[Convolution group](../../guide/topics/convolution.md) · [Same layer and filter codes](../2026-12-24-ltx-static-return/README.md) · [Earlier fixed layout](../2026-12-24-volume-return-layout/README.md)

## Result

The trained weights rule out a benefit from a dynamic *high-digit safety*
guard here. They leave a different choice open. Some transformed activation
vectors already fit in a single signed byte per input channel. Inspect the
range during preparation and use the original vector on these positions.
A short position saves one matrix issue for each of the eight output groups.

[Before the run](https://github.com/Vokerlee/tensor-inference-experiments/pull/4882)
we required both lengths, zero numerical mismatches, correct signed destinations
under both extremes, and more than 52 short positions per tile on average
to cross a work bound for immediate fixed-basis accumulation.

| Observation on 32 retained tiles of call 033 | Value |
|---|---:|
| Positions with one / two issues | 1810 / 238 |
| Short positions per tile, minimum / mean / maximum | 47 / 56.5625 / 61 |
| Planes with a safe binary32 return for the whole short alphabet | 64 of 64 |
| Largest transformed weight column absolute sum | 61659 |
| Mismatches against eight direct spatial products per tile | 0 of 262144 scalars |

These are 32 overlapping input windows from eight retained patches in
**one** LTX-Video decoder capture. Each patch of shape 256 by 4 by 6 by 6
contributes four windows of spatial origin (0,0), (0,2), (2,0), (2,2).
Positions and masks are in [result.json](result.json). No inference on
the frequency in a full layer, other clips or other networks follows.

## Arithmetic and control

Round activations in each input window to nearest even after scaling the
largest absolute value to 127. Use one scale for the entire 256 by 4 by 4
by 4 window and the earlier per-filter symmetric codes. Compare only
bias-free integer outputs under identical window codes. The capture uses
window scales so it does not establish a shared code across overlapping
windows, numerical quality relative to BF16 or the cost of generating these
codes. The compiled weight test is 128 times the absolute column sum at
most 16777216. It bounds every partial sum of exact integer products in
binary32. A single issue also requires all 256 transformed inputs in
[-128,127]. Otherwise use h = floor((x+16)/32) and l = x - 32h, return
the two dots separately and combine in integer arithmetic. The checker
casts each dot to binary32 before recombination. It evaluates the inverse
and direct integer references using exact small integers in binary64.

## Independent schedule check

For 512 tiles, a group of 128 output channels and 256 programming frames
before each of 64 panels, let S count short positions. There are
81920 - S serialized programming and issue frames. Test an all-short
and an all-long schedule and repeat the **mask only** 16 times as a
third stress case. These synthetic calendars contain no extrapolated
numerical outputs. A common shift to the return side and a separate drain
are outside these counts.

| Calendar | Programming and issue frames | Minimum residence gap | Scratch reads |
|---|---:|---:|---:|
| Short only | 49152 | 768 | 23552 |
| Long only | 81920 | 1280 | 23552 |
| Repeated mask | 52960 | 768 | 23552 |

For each calendar the checker propagates an independent signed symbol per
plane and tile. It checks all eight spatial sums, bank exclusion, live
temporary reuse, two update lanes per frame and a hold of 384 frames.
There are 36864 temporary writes and 45056 final-bank updates. Two temporary
banks of 512 vectors each cost 512 KiB. Each vector has 128 32-bit entries.
The tag table needs 4 KiB and can be prepared before the first issue.
Assume independent metadata reads, short bypass, matching delays, signed
shifts, bank forwarding and the specified scratch access. A prepared tensor
can use fixed two-word addresses with the second word skipped on short reads.

The earlier unrestricted square-basis lower bound for independent products
is 216 updates per tile for a direct scatter to eight running coordinates.
At two updates per frame this requires at least 55296 service frames even
with ideal order. Its excess over 52960 is 2336 frames in the stress case.
The bound counts a first write, excludes preaddition, and applies to
data-independent linear routes for arbitrary products. A compiler can use
the same partial factorization given the ports. The experiment establishes
no advantage over every separable inverse, measured silicon throughput,
energy, full-layer latency or hardware necessity.

## Reproduction

Use the [hosted check](../../../.github/workflows/folded-volume.yml)
at [the verified revision](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51549467769).
The [driver](../../../scripts/check_folded_volume.py) uses the pinned
NumPy, the digest-checked capture and only the range for one trained tensor
as in the [filter audit](../2026-12-24-ltx-static-return/README.md).
The [calendar](../../../scripts/folded_volume_calendar.py) takes lengths
independently of numerical values. SHA-256 of the archived JSON is
`10a17f8a1907f1e608129d1f96247836677f31b8879962d520408c402588fe10`.
