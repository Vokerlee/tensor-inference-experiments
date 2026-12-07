# Arbitrary scales avoid the binary-grid loss while sharing normalization

A shared source now retains arbitrary current scales and uses one FP32
normalization product per value for both8/9-bit queries. On48 frozen decoder
operators, receiving error stays close to the old independently divided
controls, with slightly more sparse work. Unlike the prior binary-scale
variant, it does not show a large pooled quality loss. This justifies a fresh
network comparison, not a hardware energy or standalone novelty claim.

## Explicit arithmetic contract

The current absolute maximum selects the old containing symmetric8 scale Sc.
The fine step is Sf=Sc/2. A nearest-even FP32 reciprocal of Sc is decremented
one ULP toward zero, even when the reciprocal was exactly representable.
One FP32 product u=x*r then satisfies the admitted containing range.

The existing round-to-odd carrier j=RTO(8u) fits signed11 bits. Nearest-even
integer shifts by three and two bits yield coarse and fine codes. Separate
direct controls compute RNE(fl32(x*r)) and RNE(fl32(x*(2r))). Every query agrees
on the captured sources. Rounding the fine integer again is not equivalent.
The fine range uses magnitude254 rather than the old independently selected
symmetric9 magnitude255; its scale is not rounded up to a power of two.

This changes the old FP32 division contract. The reciprocal is explicit, and
the deliberate decrement is not identical to rounding the reciprocal toward
zero. Target implementations must declare rounding and subnormal handling;
the [PTX reciprocal specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp)
also distinguishes rounded and approximate operations. A virtual instruction
does not establish native latency or support on this accelerator.

Sc must be at least twice the minimum normal FP32 value so Sf remains normal;
the reciprocal and its double must satisfy the declared domain. Unsupported
inputs require an explicit fallback. Current range observation is per row,
without per-network activation calibration or a receiving decision GEMM.

## Frozen receiving quality and work

All three old controls are actually replayed, matching prior outputs and
metrics. The three new controls use fixed coarse8 or existing S4/S8 selection:
fine only when HIGH degree is positive and within the limit. The receiving
executor uses one LOW I8 row and sparse corrections without a HIGH matrix pass.
Weights, frozen inputs and the historical FP32 retirement graph remain fixed.

| Policy | Pooled output SSE, capture0 /1 (millions) | Sparse128-component steps, capture0 /1 |
|---|---:|---:|
| Old divided8 | 25.515 /19.183 | 0 /0 |
| Old divided S4 | 25.154 /18.658 | 81294 /83366 |
| Old divided S8 | 15.137 /12.246 | 258338 /265343 |
| Shared normalization8 | 25.519 /19.171 | 0 /0 |
| Shared normalization S4 | 25.154 /18.653 | 82013 /84179 |
| Shared normalization S8 | 15.219 /12.169 | 259866 /266803 |
| Zero-point8, inherited | 19.943 /15.474 | 0 /0 |
| Range/carry hybrid, inherited | 19.843 /15.307 | 81294 /83366 |

Each case issues110912 LOW vectors per capture. Combined S4 SSE falls about
0.013% while sparse steps increase0.93%; S8 SSE rises about0.013% and steps
increase0.57%. These pooled changes are small, but individual S4 error ratios
range0.946–1.020 and S8 ratios0.921–1.021. Only23/48 S4 and24/48 S8 comparisons
improve. Pooled error is magnitude-weighted, not population accuracy.

There are3013 changed coarse codes across17891328 source values relative to
the old divider. The fine codes differ in2218237 positions because the scale
and normalization contract change. Similar pooled error does not imply equal
operators, receiving outputs or complete-network quality. The frozen graph sums
K groups before inverse transformation; a complete decoder uses its separately
validated early-inverse graph and must execute fresh trajectories.

## Paid frontend and evidence

One preparation across both captures observes17891328 values, computes77824
reciprocals, performs17891328 FP32 normalization products and35782656 integer
queries. Two separate matched queries require
two products per value, but sharing does not remove the range observer,
reciprocal, carrier conversion or integer rounding. Old divided controls have
a different semantic contract and cannot be assigned hardware savings from
software timings.

A K256 carrier would occupy352 packed bytes. The oracle actually stores512
carrier bytes, a full FP32 normalized array and full INT32 candidate arrays.
Proposed packet bytes, buffering until Sc is known, metadata, source/weight
traffic, ordinary output scales and correction service remain separate costs.
Upstream BF16 storage is retained; source sharing alone does not reduce
GENERAL traffic or prove a streaming implementation.

The [capsule](statistics/2026-12-07-shared-normalization/README.md) retains all
cases and compact evidence. An independent auditor uses two direct source
products, a mathematical normalized-carrier oracle and exact dense integer
receiving products to reconstruct every new operator output/regional error.
It checks17.89M frontend values and106.17M integer intermediates; historical
transforms, W8 preparation and retirement are shared. All63 affected tests pass,
including midpoint/FP32-neighbour, finite BF16-pattern, tail, domain and false
reciprocal/work/cost checks. These establish the stated numerical contract,
not complete-network quality, physical packing, energy or novelty.

Retain source sharing as a component and test its S4/S8 variants in a complete
decoder with strong affine/hybrid controls before further controller tuning.
The result separates binary-scale coarsening from reuse of one normalization;
neither established rounding mathematics nor ordinary scale selection is the
PhD contribution by itself.
