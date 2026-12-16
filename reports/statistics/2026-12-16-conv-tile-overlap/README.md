# Finite convolution tile overlap under shared service

This experiment follows the [shared-link fluid screen](../2026-12-16-conv-shared-link).
The first LTX-Video 0.9.7 decoder convolution has three output time
positions, an 8-by-8 spatial grid and a 3-by-3-by-3 kernel. For each of
16 spatial 2-by-2 sites and each N128 panel, execute a complete temporal
pair followed by one tail. There are 128 such work units per call. The
geometry comes from the original frozen decoder profile. There are no
new model downloads or activation tensors.

Each fixed baseline chooses independently among all eight axis subsets
for the pair and for the tail. The mixed candidates use a spatial tail
and alternate spatial or full 3D Winograd on complete pairs at shares
1/4, 1/2 or 3/4. The geometry, final output coverage and full-call
boundaries are common. Cohorts contain 1, 2, 4, 8, 16, 32, 64 or 128 work
units, with a deterministic fractional distribution over the groups.
Mode masks use bit 0 for time and bits 1 and 2 for the spatial axes.

## Schedule and accounting

Cohort stages are prepared LHS transfer, matrix operation with local K
sum, raw vector transfer, inverse, and final output transfer. Distinct
cohorts overlap between stages. In one epoch the link's active transfers
are charged together, while the array and inverse have separate service.
A raw 128-lane FP32 vector costs two link tokens, each 256 bytes. The
matrix costs two equivalent tokens per issue. The inverse costs 1, 2,
3 or 4 equivalent tokens per vector add. The last transfer is tested
with and without service on the shared link. Every epoch charges
prepared payloads in the argument buffer, including a 512 KiB fixed
reservation. Return, inverse-input and final staging use the result
buffer. Both 2 MiB capacities must hold in every epoch. The shared link
can serialize its active transfers, and dependencies cross epoch
boundaries. The witnesses include fill and drain.

The executable model assumes available prepared LHS and weight contexts.
The argument reserve does not establish context residency. In fact,
all 64 BF16 contexts of one full-3D N128 panel would occupy 2 MiB by
themselves. The test does not charge weight loads or transitions,
source-bank service, scale acquisition, arithmetic quality, or energy.
Its times are comparative service units under the declared schedules.

## Results

The mixture improves the best fixed conditional schedule in 10 of 32
case configurations. All improvements use K128. Four are for one call
and six for eight consecutive calls. There are zero improvements at
K256 or at an inverse cost of four tokens per add. Charging final
writes changes the winning complete-pair mix from one-half to
one-quarter under the two faster inverse settings. Selected witnesses:

| K | Calls | Inverse tokens/add | Shared final write | Fixed service | Mixed service |
| --- | ---: | ---: | --- | ---: | ---: |
| 128 | 1 | 1 | No | 35,128 | 33,488 |
| 128 | 1 | 1 | Yes | 37,224 | 36,144 |
| 128 | 1 | 3 | Yes | 37,464 | 37,568 |
| 128 | 8 | 1 | Yes | 295,272 | 280,064 |
| 128 | 8 | 4 | Yes | 295,656 | 361,872 |
| 256 | 1 | 1 | Yes | 26,912 | 29,976 |

For the K128 single call with final-link charging and one token per
inverse add, two-unit cohorts fit at peaks of 663,552 argument bytes
(including the reservation) and 253,952 result bytes. The best fixed
schedule transforms the temporal and first spatial axes on the
complete pair and uses both spatial axes on the tail. These are
explicit schedule witnesses, with complete parameter search over the
stated alternatives and cohorts. They do not prove that more flexible
schedules or a different resource topology cannot do better.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49700979453)
rebuilds the work from the pinned geometry, replays 28,352 epochs of
selected schedules, verifies the search results, and rejects three
modified cost or occupancy fields. The complete result capsule and
job log are retained.
