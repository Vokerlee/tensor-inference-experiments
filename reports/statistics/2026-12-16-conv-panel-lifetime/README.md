# Receiver lifetimes in panel-local convolution generation

Use the first LTX decoder call from the [finite tile screen](../2026-12-16-conv-tile-overlap).
Each panel has 128 output lanes and 16 spatial sites over three temporal
outputs. A work unit writes 12 vectors of 128 FP32 scalars. Each stripe
holds 4, 8 or 16 spatial sites in every supplied call. One panel's
weights are reused across the work units of its stripe before advancing
to the next panel. Alternating panel order reuses one resident basis
at a stripe boundary. Compare direct im2col, spatial Winograd, and the
quarter mixture of full 3D and spatial Winograd on complete temporal
pairs. The mixed tail remains spatial. The array interface uses fixed
K128/N128 and 256-byte LHS issues in both weight payload scenarios.

## Resource and receiver contracts

The spatial and mixed schedules load a shared 48-block spatial basis
per panel. The mixed schedule additionally materializes 32 blocks
with 6,144 vector adds/subtracts per panel load. The direct baseline
loads 27 blocks. INT4 payloads use 8 KiB per block, while BF16 payloads
use 32 KiB. INT4 is a conditional weight layout, without a claim that
the target implements it at this interface. The array requires local
K accumulation. One link services weight fills, LHS, raw returns and
final FP32 output writes. The inverse and generator share one vector
service. Five finite pipeline stages keep fill and drain. The preload
variant reserves a second weight buffer and uses current epochs'
free link slots to load the next panel, then available vector service
for generation. Loading completes before generation can start. Work
that does not fit remains explicitly serial between panels. ARG and
RESULT are limited to 2 MiB apiece.

- Panel-ready allows the receiver to take each output panel. It pays the
  final write without holding earlier panels.
- Resident stripe keeps all preceding panels as FP32 locally until the
  corresponding channel group is complete. It frees that exact group
  on publication of its last panel.
- Backed stripe writes earlier panels to backing memory and charges
  their rereads on the same link when the last panel publishes.

First-ready time concerns one cohort at the declared receiving boundary,
not the completion of a whole inference. Backed memory is a logical
service model. On-chip capacity, bank mapping, actual weight programming,
activation transforms and the receiver's vector computation are not
validated. All times are projections with explicit dependencies, not
physical timings. Numerical effects and energy are also outside scope.

## Results

The independent replay checks 2,556 schedules and finds 1,476 capacity
feasible. All BF16 mixed schedules fail because one materialized panel
needs 2.5 MiB before input staging. In the hypothetical INT4 layout,
mixing wins on total service at 24 and 32 calls for panel-ready and
backed-stripe receivers. It wins in none of the tested resident cases.
The best fixed candidate in these comparisons is spatial Winograd.

| Receiver | Calls | Best fixed service | Best mixed service | First-ready fixed / mixed |
| --- | ---: | ---: | ---: | ---: |
| Panel-ready | 16 | 597,120 | 619,360 | 4,128 / 12,576 |
| Panel-ready | 24 | 892,032 | 862,080 | 4,128 / 10,160 |
| Panel-ready | 32 | 1,186,944 | 1,144,704 | 4,128 / 10,160 |
| Resident stripe | 8 | 320,832 | 504,704 | 74,016 / 126,592 |
| Backed stripe | 24 | 947,088 | 924,656 | 783,600 / 758,096 |
| Backed stripe | 32 | 1,260,432 | 1,228,272 | 1,041,648 / 1,005,392 |

For the 24-call panel-ready winner, peak argument and result usage
are 1,449,984 and 253,952 bytes. Greater throughput comes with a later
first-ready output than in the fixed witness. In the resident contract,
seven preceding panels require 42 KiB per stripe unit before pipeline
scratch. Two MiB thus hold at most 48 such units. Calls at 12 and beyond
have no fitting resident schedule in this tested grid with the minimum
four-site stripe, including the stage buffers. This is an explicit
storage condition, independent of how fast the matrix issues run.

For a panel-ready receiver at K128, a lower bound for any fixed pair
and tail axis choice is 288 tokens per work unit even when weight service
and fill/drain are erased. To check the bound, the complete temporal
pair needs 216, 144, 96 or 64 issues and returns 8, 16, 32 or 64
vectors with zero through three transformed axes. Its one-position
tail needs 108, 72 or 48 issues and returns 4, 8 or 16 vectors with
zero through two spatial axes. Adding the temporal axis on the tail
increases both projected demands. For each combination use the
maximum of twice the issue count and the issue count plus twice the
return count plus 24 tokens for final writes. The minimum is attained
using spatial two-axis transforms on the pair and the tail. Thus the
24-call lower bound is 884,736, above the mixed schedule's 862,080;
the 32-call comparison is likewise strict. This certificate applies
to a fixed choice per region, not arbitrarily interleaved transforms.
It is specific to the modeled projection. The backed witnesses beat
only the compared finite schedules. In the ideal link-only comparison,
earlier-panel rereads raise the mixed per-unit service to at least 293
before weights, already above the ideal spatial array service of 288.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49704022914)
rebuilds tile demands, receiver state events, weight windows, peak
occupancies and first-ready times. It rejects three modified fields.
The full cases, outcome grid and original job log are preserved.
