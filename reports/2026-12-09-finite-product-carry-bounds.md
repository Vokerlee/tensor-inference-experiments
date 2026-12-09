# Finite product codebooks refine a fixed-exponent carry bound

This separate supporting analysis asks for the maximum aligned magnitude when
products come from a finite source format. It assumes normalized products,
one common exponent, no intermediate normalization and a separate sign field.
It is not a model inferred for a physical systolic PE.

For source fraction bits f, put L=2^f. Source significands are a/L and b/L,
with integer a,b in `[L,2L)`. For each a, a normalized product from the
above-two branch is smaller than the legal choice b=L. Hence the largest
product comes from the predecessor below `a*b = 2*L^2`, and its exact maximum
requires only L predecessor checks rather than all L² pairs.

For aligned precision p=24+g, g=0 or 1, let P be that product maximum in
integer grid units and let `C=(2^24-1)*2^g` be the external FP32 accumulator
maximum on the same grid. The exact all-positive magnitude bound is `K*P+C`.
Its integer bit length gives the required magnitude width; arbitrary signed
partial sums cannot exceed the sum of magnitudes. Source peaks can be jointly
attained near exponent zero in the tested formats. Physical sign conventions,
product renormalization and output rounding remain separate.

| Format | Maximum normalized product significand | Extra magnitude bits, K128 | Extra magnitude bits, K256 |
| --- | ---: | ---: | ---: |
| E2M1 | 3/2 | 7 | 8 |
| E5M2 | 15/8 | 7 | 8 |
| E4M3 | 63/32 | 7 | 8 |
| BF16 | 32767/16384 | 8 | 9 |
| FP16 | 1048575/524288 | 8 | 9 |

Both g values give the same additional-bit counts. Full enumeration, independent
predecessor calculations and all 10,240 width cases agree. The finite source
significands also cover normalized subnormal significands as a subset.

For E4M3 at K256, `256*(63/32)+(2-2^-23) < 512`, refining the generic
unrestricted-term bound. This uses elementary finite-range arithmetic and
does not establish an energy saving or a new general carry theorem. Raw product
alignment with two integer bits has different conventions and must not silently
reuse this normalized-product table.

The [paired normalization study](2026-12-09-normalization-observability.md)
addresses an observation question separately. All original mathematical arrays
and controls are in the [shared complete capsule](statistics/2026-12-09-normalization-observability/README.md).
