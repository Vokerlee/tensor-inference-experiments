# Reduction width, Winograd axes and output arithmetic

The pinned decoder shapes show that wider K changes which transform dimensions
are worth executing. A single nominal product-count preference also misses
external partial-sum and inverse-transform work. The retained analyses are
conditional work inventories, with no numerical inference or energy measurement.

## Matched counts and scope

The [complete evidence](statistics/2026-12-04-winograd-reduction-axis-costs/README.md)
retains all shapes, alternatives and hashes. Dense channel/tap packing is assumed.
Each executed call retains its own boundaries; successive causal chunks are not
silently combined. N is128; K is128 or256, representing different interface
geometries rather than automatic support for a particular integer format.

The reduction screen includes F2/F4 and chooses direct valid points or a masked
transform at every boundary tile. Over the same full-3D-eligible operators:

|Decoder|K|Tile output extent|Spatial partial vectors|Full3D partial vectors|
|---|---:|---:|---:|---:|
|LTX|128|2|20,908,032|15,679,488|
|LTX|256|2|11,988,992|11,000,832|
|LTX|128|4|11,760,768|7,693,056|
|LTX|256|4|6,743,808|5,370,624|
|Wan2.2|128|2|132,169,728|102,828,032|
|Wan2.2|256|2|66,084,864|51,417,088|

For LTX F2, full3D is no better than spatial on0% of eligible MACs atK128,
but42.616% atK256. The eligible set is751.502G MACs,99.9968% of this decoder's
matrix/convolution inventory. For Wan F2,16.823% of full3D-eligible MACs have
no full3D advantage at either width. These are MAC-weighted coverage fractions,
not fractions of energy or whole-generator work. Narrow 2D layers reversing
the direct/spatial ordering cover only about0.0082%/0.0062% of SANA/SDXL
candidate MACs; that isolated case is a weak aggregate motivation.

## Output work and stronger alternatives

The separate F2 screen enumerates all axis subsets with fixed masked tails.
For d transformed axes, each full output tile has2^d values and4^d transform
coordinates. If g K groups contribute to a coordinate, external K accumulation
requires4^d(g−1) vector additions. The separable inverse adds0,4,24 or112
vectors per tile for d=0,1,2 or3. All vectors here have128 FP32 lanes.

For C128 and one complete2×2×2 output region atK256, spatial and full3D each
emit64 partial vectors. Their external accumulation plus inverse counts are
80 and112 additions. Logical transformed weights are48C and64C per output
channel, respectively; padded weights differ too. This is a concrete case
where full3D's ideal multiplication reduction provides no interface advantage.

Input transforms, prepared weights and three output schedules are retained
separately. Keeping K sums internally reduces external emission but requires
real accumulation support. Inverse-before-K-sum changes arithmetic and can
reduce retained state while increasing inverse work. Neither is free.

One-axis alternatives do not materially reduce partial-vector totals beyond
the best direct/spatial/full3D choice in these profiles. AtK256, however, tie
breaking by external additions reduces this count by15.522% in SANA and11.137%
in SDXL, with input-transform additions lower by11.740% and8.889%. These are
component counts, not system savings. LTX gains no extra choice from adding
one-axis candidates; its meaningful split remains spatial versus full3D.

## Interpretation and limits

Tensor-product3D Winograd and inverse overhead are established
[prior work](https://pmc.ncbi.nlm.nih.gov/articles/PMC5698830/). Trained3D
Winograd coordinate sparsity also has a
[final2025implementation study](https://doi.org/10.1007/s11432-023-4340-9).
Axis selection and a mode bit alone are not new algorithms.

The existing [complete decoder controls](2026-11-24-winograd.md) already show
that shape-only one-axis selection can worsen final image fidelity. Therefore
this geometry cannot select a numerically valid policy. F4 conditioning,
activation ranges, scale retirement, source gathering, weight reloads, bank
ports, transform-state traffic and whole-model task quality remain required.
Reducing input precision never reduces the declared128-FP32 output width by
itself. Software execution time is not a target timing measurement.
