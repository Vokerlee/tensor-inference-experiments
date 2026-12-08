# Packed complex products: fewer fixed issues, more valid arithmetic

This report records the primitive and projection stage. A subsequent
[executed receiver gate](2026-12-08-packed-components-receiver.md) now checks the
complete current decoder; the larger-cohort storage/event projections below
remain distinct from that fixed-R16 execution and from physical hardware.

A standard real embedding is a stronger fixed-width control for short complex
K groups. Two packed K<=256 integer dots replace three short Karatsuba dots
without changing component codes or integer results. Complete source-header
replay projects9.62% fewer array/return vectors on the existing24-layer scope.
A common memory budget preserves that advantage, but useful MAC work and some
weight traffic increase. This is a working numerical primitive and a projected
storage comparison, not a new identity, new full forward or energy result.

## Exact product contract

Let ar and ai be R-by-K real/imaginary activation codes, and wr and wi be
K-by-N weight-code matrices. All codes lie in[-127,127], K<=128 and N<=128.
Each complex source row shares one scale; each weight output shares one scale.
Define

```
L = [ar,ai]
Wreal = [wr;-wi], Wimag = [wi;wr]
real = L @ Wreal, imag = L @ Wimag.
```

L has2K columns and is packed once, then reused by both ordinary products.
The two weight banks contain4KN codes, versus3KN for the three-product form.
Useful multiplication count increases from3KN to4KN for a dense complex product,
but physical K padding can make two longer issues cheaper than three shorter
ones. At K256 the embedding would need a different schedule; this control keeps
the original three-product path there.

`packed_complex_products.py` executes actual `torch._int_mm` products with its
ordinary K256/N128 padding. Independent INT64 four-product checks cover K/N tails,
zero inputs, signs, invalid ranges and original coherent grids. Each restored
component is bounded by256*127^2=4,129,024, below2^24. At a shared component grid,
integer results equal Karatsuba's exactly; applying the original source-then-
weight scales preserves those component words. Unequal component scales are
outside this primitive's contract. This is not a claim about analog conversion.

The host reference validates arrays, packs source codes and allocates prepared
banks. Those contract-validation scans are not a proposed free hardware observer.
Packing assignments, caller/source/prepared byte inventories, fixed returns and
native work are recorded. Integration still needs actual encoded-buffer lifetimes,
source routing, typed K stores and the original inverse order.

## Static selection and a complete source replay

Selection applies to an entire complex orbit/K group across every output panel.
K must be at most128 and all three original prepared weight forms must be live
in every panel. This conservative prepared condition avoids a new runtime
selector or retention of two source families. Larger K and other prepared-support
cases keep the old path. Current component support is existing metadata.

For admitted groups, the new two dots issue2 times the number of rows where
at least one component is nonzero. This does not exceed the old coherent
three-form row count. The profile first audits the original campaign, then
reconstructs complete contexts without renumbering later inverse coordinates.
It reuses all591 current source records and24 layers from the fixed-difference
coherent run. These are source/context projections, not a new decoder execution.

Across the complete source scope, array/ordinary-return vectors fall from639,216
to577,696. Geometrically valid MAC slots rise from16,304,766,976 to17,311,727,616,
while geometric padding slots fall from4,641,062,912 to1,618,214,912. Valid slots
include numerical zeros: these are not counts of nonzero products or actual
multiplier-gating energy. Every return still carries128 FP32 scalars.

## Same-budget inventory and weight events

All cases use the existing FP16 row-wise column inverse, four row engines,
a32-packet queue, one persistent RHS context and common encoder/receiver/register
reservations. Main argument and result budgets are each2MiB. Additional argument
budgets512KiB/1MiB and both logical/padded source layouts are separate sensitivity
cases, not changes to the main architecture.

One packed LHS replaces three retained source forms for a selected complex pair.
With paddedK256 storage and K128, a complete region uses26 source vectors rather
than46; logical code storage is36K rather than46K. All old scale/support metadata
remain reserved. Added mode descriptors and one256-byte scratch are explicit.
The padded RHS cache-slot size stays unchanged, although each selected prepared
bank contains more useful code bytes. Source rearrangement/ports are not proved.

The first packed variant retains all old raw-prefix reservations. The second
projects direct real/imaginary component updates and removes them **only** if
every complex context in that layer is packed. That numerical schedule has not
yet been integrated into the complete receiver; this variant remains a proposal.
Both retain typed coordinates, spatial state, output copies, version tags,
queues and inverse-engine storage.

| Main2MiB/2MiB control | Array vectors | Padded PE-program bytes | Useful backing-fetch code bytes |
|---|---:|---:|---:|
| Original fixed difference | 639,216 | 316,014,592 | 251,199,488 |
| Packed, old prefix reserve | 577,696 | 289,800,192 | 263,323,648 |
| Packed, proposed direct components | 577,696 | 282,722,304 | 257,818,624 |

Padded programming decreases8.30% or10.54%; useful backing code increases4.83%
or2.64%, respectively. Cohort changes are selected under each complete budget,
not credited as a fixed-cohort traffic reduction. One-slot cache misses and
PE programming are distinct modeled events even when counts coincide here.
They are not measured chip transfers. This control does not supersede the
stronger F2/F4 quality/cost comparisons or establish a preferred whole-model path.

An independent auditor imports none of the new selector, storage planner,
context projection or native-dot functions. It rebuilds all432 inventories and
source-derived event traces across six scenarios, checks maximal cohorts and
complete layer coverage, and rejects corrupted source/prefix/MAC/mode/aggregate
claims. This checks the declared model, not physical bank feasibility.

## Conditional energy boundary

For the proposed direct-component main variant, a simplified difference is

```
DeltaE = +1,006,960,640 * e_valid
         -3,022,848,000 * e_padding
         -61,520 * e_vector
         -33,292,288 * e_program_byte
         +6,619,136 * e_backing_byte + DeltaE_other.
```

Each coefficient is a measured/projected count delta. The e terms are unknown
energy prices for distinct edges: geometrically valid/padding arithmetic slots,
fixed input/return vectors, padded cache-to-PE programming and useful backing
data fetched to the argument cache. DeltaE_other includes packing, preparation,
metadata, state, inverse and content-dependent switching effects. This expression
requires those edges to be characterized without double counting; it is not a
calibrated energy estimate.

Ignoring every other edge and assuming common per-category arithmetic prices,
array-only savings require padding slots to cost more than approximately0.3331
of valid slots. Perfect padding gating instead makes array arithmetic worse.
With similar valid/padding costs, fewer physical slots help. Neither assumption
is established for the target. Weight delivery and fixed-return costs can change
the outcome, and are precisely why rank or issue count alone is insufficient.

## Established methods and evidence limits

[Van Zee](https://doi.org/10.1137/19M1282040) describes induced real-kernel
packing and a two-product variant for separated component storage; real embedding
is established. [Caday's modular2M](https://arxiv.org/html/2609.05419v2) instead
uses two same-size products per compatible modulus and sufficient residue range.
Our doubled-K embedding is not that algorithm. [HALO](https://doi.org/10.1109/IISWC66894.2025.00026)
already targets complex products, redundant fetches, utilization and per-layer
mode choice in systolic hardware; only its institutional abstract was read.
These prevent a generic complex-packing or hardware-mode novelty claim.

[Complete statistics and provenance](statistics/2026-12-08-packed-complex-products/README.md)
preserve the clean profile at `9e61ebb1`, independent audit at `4a23e5c1` and
explicitly separate earlier local prototypes. The scoped regression passes1,549
tests with two existing dependency warnings. Clean profiling peaks at331,165,696
bytes; complete scoped tests at1,336,270,848 bytes, with no memory-pressure/OOM
events. The earlier supplementary native pilot encountered soft pressure,
retained in its own log; no hard-limit/OOM event occurred. All jobs use3GiB hard,
2.5GiB soft memory limits, no swap, two CPUs and a live4GiB Windows-host space guard.
No models or output tensor archives were created. Host time is not chip time.

A [separate equal-component mask gate](statistics/2026-12-08-packed-complex-mask-gate/README.md)
checked whether the same packed weight contexts could avoid extra arithmetic
when source components are equal. A native synthetic reconstruction works, but
none of61,450 statically admitted current source rows has that nonzero relation.
A new detector would therefore pay millions of comparisons/reductions without
benefit here. This variant was not promoted to the execution path. The earlier
complete decoder's equal-component opportunity occurs outside this selected
packing scope; aggregate pattern counts must be intersected with actual admission.
