# Current inverse-axis scale sharing: numerical gain, prepared-bound counterexample

Current range selection can defer part of the F2 inverse's scaling without an
extra matrix product. Across 48 frozen decoder operators it reduces scale-vector
work by19–36% at two global range thresholds. It does not reduce native INT8
matrix vectors, argument traffic or fixed FP32 returns. This is a checked
component, not a selected PhD solution or measured energy improvement.

A stronger comparison rejects the new current-source L1 observer for narrow
prefix allocation: prepared weight bounds give exactly the same widths and
payload for every tested policy. Its extra runtime reduction buys nothing here.

## Algorithm and arithmetic contract

Use post-transform symmetric INT8 codes in [-127, 127], K groups at most 256 and
N panels at most 128. Coordinates i,j run 0..3. For one column j, prepared weight
steps are common across i. OFF retains individual current activation steps and
scales each coordinate product before the vertical inverse. ON shares a current
activation step across those four coordinates and scales the two vertical
outputs instead. Both modes use the SAME prepared weight codes.

The current range guard admits ON if its shared step is at most R times the
smallest nonzero coordinate step, and source-support flags predict fewer scaled
vectors. All thresholds are global controls; source SSE and receiving errors do
not select the mode. The reference evaluates competing products for validation,
not as deployed controller work. Both inverse axes and fixed ON/OFF are retained.

With P an integer dot, F2's vertical outputs are P0+P1+P2 and P1−P2−P3. A dot's
absolute bound is 127²K≤4,129,024, and every vertical prefix is below2²⁴. Under the
declared exact native-dot/IEEE-FP32 contract, the vertical additions therefore
remain exact integers even on the current FP32 return path. Deferring scaling
alone requires no INT32 conversion. This does not establish exact photonic ADC
arithmetic or an arbitrary hardware accumulation contract.

Current ranges require buffering before encoding. A deployed four-coordinate
encoder needs transient4K values, code retention/reuse across N, current scale
and zero reductions, mode tags and receiver scheduling. The reference retains
whole tensors and is not a bounded streaming frontend or bank implementation.

## Frozen-operator results

These are 48 old convolution operators from two captured inputs, 76 K groups and
4,521,984 output words. The source-only screen reads 17,891,328 transformed source
values without opening checkpoint weights. Native products later validate all
output channels. No new model, capture or output-array archive is introduced.

| Control | Column pooled output relative L2 | Column scale vectors | Row pooled output relative L2 | Row scale vectors |
|---|---:|---:|---:|---:|
| Independent source and weight steps |0.01792922|221,824|0.01792922|221,824|
| Shared-axis weights, activation OFF |0.01927121|221,824|0.01895362|221,824|
| Shared source/weights, early scaling |0.02372726|221,824|0.02258735|221,824|
| Same shared codes, late scaling |0.02372726|122,624|0.02258735|122,624|
| Current guard R=1.5 |0.01927125|198,518|0.01895493|202,322|
| Current guard R=2 |0.01927745|172,374|0.01895891|178,978|
| Current guard R=4 |0.01931346|141,673|0.01898488|146,378|

The norm is pooled against the captured original FP64 convolution. Prepared
weight grouping causes most of the additional discrepancy. Row sharing has a
better quality/smaller scale-saving tradeoff than column sharing here. Rounded
early/late table values do not imply identical FP32 outputs. Complete decoder,
image/video quality and population robustness remain untested.

Every case issues 221,824 native INT8 vectors; the current range policy makes
zero decision matrix products. Their padded 256-byte source vectors total
56,786,944B and fixed 512-byte returns113,573,888B in every case. Scale-stage
work reduction cannot be reported as the same percentage of operator energy.

Column coordinate outputs match all 48 historical outputs byte for byte. The
row inverse changes FP32 association and matches none of those historical
hashes, while matching 48/48 independently accumulated row-axis references.
All historical coordinate source/weight grids match. A fresh column replay
preserves all 48×7 numerical records and every pre-existing work field exactly;
it adds prepared-weight identities and independent-reference checks.

## Prefix widths: compare the observer with prepared information

Before products, let Li=sum_c|qA[i,c]|. Then |P_i,n|≤127Li. The two retained
vertical roles need bounds127(L0+L1+L2) and127(L1+L2). The last P3 contribution
is forwarded at retirement rather than written back. Byte widths16/24/32 can
be chosen from these bounds before allocation. In the geometry-only worst
case, the first role needs25 signed bits and the second24. Allowing−128 in the
code domain changes the latter to25; symmetric-domain assumptions matter.

The alternative prepared bound uses 127 sum_c|qW[i,n,c]| for each coordinate
and output lane, then takes the maximum of the required prefix over N. Sixteen
source-presence patterns select a prepared width entry, without a new current
magnitude reduction. A width-only table for both roles needs 8B per inverse
column/K/N panel, or 32B for four columns. This is a known bound, not a new
algorithmic identity.

Both plans apply the SAME code-zero gating, source modes and dead-store
elimination. Every active ON role in these captures selects 24-bit packed
vectors: 96 words for N128. Prepared-weight-only, current-source-only and their
joint minimum have EXACTLY equal planned traffic in all eight policies.
Current L1 processing would add 17,813,504 reduction additions per policy,
plus absolute values, headers and timing, for zero incremental width benefit.

| Guard | Column vertical payload saved | Row vertical payload saved |
|---|---:|---:|
|R=1.5|5.78%|4.84%|
|R=2|12.36%|10.75%|
|R=4|20.16%|19.02%|
|Always ON|25.00%|25.00%|

The common zero/liveness-gated FP32 vertical baseline transfers 265,945,088B.
These are word-aligned payload plans, not an executed arena or SRAM energy.
Four output planes remain FP32; per-scope total plane-payload peak ratios for
R2/R4 reach 1.0, so no universal residency improvement is established. Modes,
widths, source flags, code cache, provider scratch, codec and bank service are
additional. Independent bank row addresses and shared-row decoding need separate
service models; fixed 512-byte alignment can erase the byte gain.

The prepared tables also cover EVERY source-presence pattern, beyond the
observed inputs. Their largest bound across both axes is 3,789,807, below 2²²;
none of the nonzero prepared bounds reaches the 32-bit fallback or fits 16 bits.
Thus a fixed 24-bit ON-state format is safe for these prepared weights under
ANY symmetric-INT8 activation codes. It does not need the per-pattern width
table. Current-source norms could conceivably enable 16-bit state on other sparse
inputs, but they never do in the captured cases. This strengthens the fixed 24
control; it does not prove that dynamic bounds can never help other workloads.

## Conversion costs and stronger baseline

The existing uncompressed late-FP32 collector already defers scaling with no
new conversions. Packing its integer-valued prefixes instead requires FP32→I32
on active ON inputs and I32→FP32 at retirement. At R2 this adds 21,453,056 scalar
conversions for column mode and 18,762,496 for row mode. Relative to the early
control, those are about 1.7 conversions per saved scale multiplication; relative
to the stronger late-FP32 control, packing saves NO additional multiplications.
Its gain must therefore pay for conversion and codec using actual memory service.

A proposed native-I32 return could defer conversion instead, while retaining the
same 128×32-bit width. That is a separate ISA/route modification, not a capability
of the current fixed-FP32 interface. No energy or speedup claim follows from it.

## Postprocessing can still be a service bottleneck

The executed eager inverse performs 57,409,536 scalar additions, or 448,512
full-width vector actions. With both scaling multiplies, the early control
requires 892,160 vector-ALU actions versus 221,824 array vectors. Column R2/R4
reduces that shared post-ALU demand to 793,260/731,858; row gives 806,468/741,268.
This comparison cannot be dismissed by comparing scalar-operation count to MAC
count: the units have very different parallelism.

Conversely, separate one-vector-wide source/weight multiply pipelines plus an
adder pipeline can hide all scale reductions. With the eager add graph their
necessary demand is 448,512 at one add vector/tick for EVERY control, or 224,256
at two, before the array floor 221,824. A shared ALU sustaining four actions/tick
also leaves almost no difference after the array floor. These are aggregate
ideal-overlap service bounds under explicit alternative resources, not achievable
schedules or physical clock measurements. Known-zero-pruned/fused inverses may
be stronger than the eager graph; frontend/controller work and memory service
are omitted and still paid. [Complete service counts](statistics/2026-12-08-axis-post-service/README.md)
preserve all modes and rates. Four additional tests bring the regression to 544.

## Prior work and interpretation

[Chikin2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chikin_Channel_Balancing_for_Accurate_Quantization_of_Winograd_Convolutions_CVPR_2022_paper.pdf)
already studies current-input Winograd scales. [Pan2025](https://arxiv.org/abs/2412.19867)
and the [quantized-Winograd disclosure](https://patents.justia.com/patent/20260134055)
already discuss group-wise quantization and row/column-compatible output scales.
Generic scale commutation, integer bounds, narrow prefixes and known zero
suppression are not claimed as new. This study checks a particular online
operand-sharing policy and exposes its quality and cost limitations.

The useful component is a cheap current-range choice between legal scale
boundaries. Current-L1 prefix allocation is deprioritized because a stronger
prepared control matches it exactly. Further work needs a larger operator/traffic
benefit and complete-model quality, rather than more thresholds on this proxy.

## Reproduction and evidence

[Ten hash-verified statistical payloads](statistics/2026-12-08-axis-scale-sharing/README.md)
preserve both source screens, all three receiver campaigns, 1,064 independently
checked current-header policies, prepared bounds, layout plans and resources.
Raw/source numerical arrays remain separate regenerable inputs; none are added.

Restore the attachments under their original results paths, then run:

```sh
python scripts/probe_inverse_axis_sources.py --parent results/raw-winograd-frontends-20261206/report.json --output results/new-axis-source
python scripts/probe_axis_scaled_receiver.py --parent results/raw-winograd-frontends-20261206/report.json --axis column --output results/new-axis-column
python scripts/probe_axis_scaled_receiver.py --parent results/raw-winograd-frontends-20261206/report.json --axis row --output results/new-axis-row
python scripts/screen_axis_prefix_plans.py --source results/new-axis-source/report.json --column results/new-axis-column/report.json --row results/new-axis-row/report.json --output results/new-axis-prefix
python scripts/screen_prepared_axis_prefixes.py --source results/new-axis-source/report.json --raw results/raw-winograd-frontends-20261206/report.json --column results/new-axis-column/report.json --row results/new-axis-row/report.json --output results/new-axis-prepared
```

All experiments ran under 3GiB RAM/no-swap/2CPU/live disk guards; no OOM occurred.
One prepared-screen attempt rejected an older column report lacking weight-grid
identities; the fresh exact column replay supplied them. The 540-test regression
passes. Host execution durations and memory peaks describe validation resources,
never accelerator cycles, power or energy.
