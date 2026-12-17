# Causal scales and receiver admission on a learned GEMM panel

Transfer the scale-commitment rule from
[banked im2col and Winograd](../2026-12-17-conv-causal-scale-ready)
to the learned ConvNeXt V2 `stages.1.blocks.0.mlp.fc2` panel. The
input data are the same 48 BF16-rounded source rows, 768 reduction
channels, 128 learned output lanes, and captured biases from the
[learned panel certificate study](../2026-12-16-block-energy-dual).
The three blocks each use K256. A diagnostic scaled RMSNorm acts
on the full affine result. The modeled integer dot accumulation
is exact within its declared lattice and width. The output comparison
uses the captured layer and imposed receiver, without a model-task
metric or a silicon timing claim.

## Weight scales and declared accumulator widths

Quantize the captured weights to symmetric W8 power-of-two codes.
The block mode shares one weight exponent across all 128 lanes of a
packet. The lane mode gives each output lane its own exponent per
packet. Both share one activation exponent per input block. Therefore
the physical shift of one activation block can vary across lanes.

The solver starts from each block's minimum covering activation
exponent and applies the declared signed width to each lane's
three aligned integer partials. It uses the full activation code limit
times that lane's compiled weight L1 norm for each dot bound. A lane
forces the necessary lifts of the shared activation exponents. Iterate
until no lane needs a lift, or report infeasibility within the declared
integer shift range. Complete enumeration checks 162 small cases
with different weight exponents across lanes. The bias is applied
after the declared integer reduction.

The output is compared with two references. The W8 reference applies
the same decoded weights to the original BF16 activations. It isolates
activation rounding. The native-weight reference uses the captured
weights and the same original activations. Its error includes changes
from both quantized operands. The error budget is a norm on the
scaled normalized output, with the same epsilon in both evaluations.

| Weight exponent layout | Signed width | Feasible rows | Minimum headers retained out of 144 | Rows within 1/64 of W8 reference | Rows within 1/64 of native-weight reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block | 22 | 48 | 112 | 48 | 46 |
| Block | 23 | 48 | 144 | 48 | 46 |
| Block | 24 | 48 | 144 | 48 | 46 |
| Lane | 22 | 0 | — | — | — |
| Lane | 23 | 48 | 80 | 48 | 48 |
| Lane | 24 | 48 | 144 | 48 | 48 |

At 22 signed bits eight lanes in the full-code lane-exponent mode
already exceed the width with unit alignment shifts. Its largest
compiled sum is 2,343,023, compared with the limit 2,097,151. Lifting
scale exponents cannot reduce this unshifted envelope. The cap
experiment instead admits code magnitudes up to either 63 or 127
while retaining the INT8 carrier and the same compiled weight codes.
Seven cap patterns pass the unshifted precheck. Ranking their feasible
solutions by a scalar half-step energy envelope chooses the uniform
63-code pattern on every sampled row. It fits all 48 at 22 bits and
preserves the output tolerance of 1/64 on 32 W8-reference rows and
24 native-weight-reference rows. The mixed menu adds no improvement
over its uniform member under this ranking rule.

## Causal scale replay

The raw bank calendar has eight bundles with 16 BF16 values per word.
It models shared or separate write and read service. Exponent and
exact-peak hints require one and two bytes per word, respectively,
on the same eight-byte-per-slot producer sideband. The controller
compares the least scales obtained from lower and upper covering
requirements and commits a packet only at equality. It reserves the
full-row exact solve and starts optional scans only when they fit
before it. The model uses a fixed issue order, one-beat converter
acceptance, and two slots of packing latency.

At 23 signed bits, lane scales and shared ports, the one-byte hints
commit 29 of 144 packet scales before those packets' exact peak
completes. With two modeled solver slots they advance last issue
on 27 of 48 rows, totaling 85 slots across all 48. With block scales
at the same width, they advance all 48 rows by a total of 58 slots,
even though every commitment occurs at or after the packet's own
peak. The other packets' unknown covering scales account for that
headroom. The two-byte descriptors advance zero of those rows at the
same sideband rate and service charge. These outcomes use the same
final headers, including the original fallback computation.

## Receiver quality versus scale readiness

For sparse output projections, sum the measured reference-coordinate
energies as a lower anchor `L` on the squared norm including epsilon.
Compute an upper bound `E` on the affine perturbation energy. This
test admits tolerance `1/k` on the scaled normalized output if
`4 k^4 E <= (4 k^2 - 1) L`. It follows by bounding the change of
the normalized vector in the space extended by `sqrt(epsilon)`.
The test uses the same W8 weights for the reference and the candidate.

The affine error upper bound uses a compiled spectral cap of the
effective weight matrix. Compare worst allowed half-steps, word
exponent bounds on the residual, residual energy measured during
packing, and a projected refinement which accounts exactly for the
selected error coordinates and bounds the rest. The latter requires
a reference and an error probe of each selected position. Reference
projections share a product-rate station. Residual probes can enter
the same station once their encoded blocks are ready. The modeled
station can fill a slot with operations on more than one word.
Candidate packing may proceed before a certified issue; the wide
fallback keeps its original source. Its two K128 issues per block
provide the wide timing reference used here.

For the 23-bit lane layout and eight probes, the half-step test
certifies 6, 0 and 0 rows at tolerances 1/16, 1/32 and 1/64.
Measured residual energies certify 13, 4 and 0. The projected test
certifies 44, 6 and 0. All 48 pass even 1/64 in the exact receiver
comparison. Giving the projected test the true reference norm
still yields 48, 6 and 0 at the three thresholds. Giving the observed
anchor the true affine error energy yields 48, 48 and 48. In this
fixture the error envelope accounts for the strict-budget gap.

The eight reference probes alone need 6,144 products per row, compared
with 98,304 products in the panel. The projected refinement adds another
6,144 probe products. Even at an optimistic 2,048 observer products per
slot, none of the certified all-narrow rows issues its last block
strictly before the wide path in the tested calendar. This is the
combined consequence of the certifier's availability and the limited
issue savings in this three-block panel. The timing numbers parameterize
resource availability and service; they do not establish an implemented
observer or a performance result for this network.

## Reuse of useful wide partials as a reference anchor

The alternative executes the first one or two blocks as ordinary wide
partial products on the same decoded weights. It retains their sum
with the bias as an anchor. For the remaining blocks, a compiled
spectral cap and source energy bound the norm of the unseen wide
contribution. The reverse triangle inequality then lower-bounds the
original affine norm. A second anchor uses signed positive and negative
source sums and compiled weight intervals over either 32- or 256-lane
groups. It translates each output coordinate interval by the useful
prefix result. Both use exact tail encoding energy in the residual
bound. The anchor products are part of the desired wide computation and
the policy avoids separate reference projections. The evaluator still
charges the wait for the anchor, remaining scale selection and packing.

With per-lane weight exponents and a 22-bit accumulator, two remaining
full-code INT8 blocks are incompatible on this panel. Every lane's
unshifted bound fits. However lane 64 requires the activation exponent
difference `e[1]-e[0]` to be at least `+1`, and lane 51 requires it to
be at most `-1`. Each interval follows by bounding a two-term shifted
sum on either side of the alignment point. The contradiction is
independent of the maximum exponent explored by the solver.

Allowing one tail block to restrict its code magnitude to 63 restores
feasibility on all 48 rows. The selector keeps cap 127 for the second
tail block on 41 rows and for the first tail block on seven. All 48
actual outputs pass 1/64 against the W8 reference. The tested reused
anchors certify zero with this two-narrow-block mode. Even the true
reference norm together with the same spectral error bound certifies
only 4 rows at 1/32. The width repair and the numerical admission
therefore have different outcomes.

With two wide blocks and one full-code INT8 block, the exact output
passes 1/64 on all 48 rows. The following certificates use the prefix
products already issued for the desired result.

| Reference anchor | 1/16 | 1/32 | 1/64 |
| --- | ---: | ---: | ---: |
| Prefix and spectral tail norm | 43 | 31 | 3 |
| Prefix and signed intervals over 32 lanes | 43 | 31 | 3 |
| Prefix and signed intervals over 256 lanes | 28 | 4 | 0 |
| True reference norm, bound held fixed | 48 | 48 | 35 |

This changes the execution from an all-narrow path to five modeled
issues instead of six wide issues. In the fixed single-row shared-port
calendar, it still finishes at least four slots after the wide path
even with zero extra certificate service. A calendar with resident
operands or overlap across rows would require its own comparison.

## Evidence

The [source replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49950848600),
[receiver-gate run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49951188819),
[probe-rate replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49951519221),
[code-cap run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49951617290),
[reused-prefix run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49952093533),
and [final verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49952618596)
agree on their overlapping arithmetic and validated width outcomes.
The final replay covers 288 learned configurations from 48 captured
rows, 162 exhaustive small-scale cases, the capped variants, and the
reused prefix. It verifies all certificate passes against the signed
radical comparison for the recomputed normalization. The
[archive index](index.json) binds the six hosted runs and 17 frozen
input and source blobs.
