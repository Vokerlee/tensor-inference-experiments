# One bounded carrier preserves integer format-selection queries

A signed ten-bit quarter-grid carrier reproduces direct integer-microfactor
FP4, direct POT5 and the fine integer reference on all29687808 saved SANA/LTX
source values. Both [lattice selection rules](2026-12-06-lattice-format-selection.md)
therefore receive identical codes and produce identical scores/modes. This
is a numeric frontend building block, not a measured energy advantage or a
new rounding mode.

## Contract and established arithmetic

For an explicit binary base beta=2^E and normalized source u=x/beta within
[-120,120], encode j=RTO(4u), where RTO preserves exact integers and chooses an
adjacent odd integer otherwise. Its magnitude is at most480, fitting signed10.
Every half-integer threshold t maps to an even integer4t. Faithful odd rounding
cannot turn an inexact source into such an even boundary, preserving the
less-than/equal/greater-than relation exactly.

This applies established round-to-odd arithmetic; see
[Boldo and Melquiond2008, §III](https://guillaume.melquiond.fr/doc/08-tc.pdf).
Their rounding/sticky-bit principle and safe rerounding are prior art. A bounded
fixed-query carrier and its implementation/usage require separate checks.
No novelty claim is made for those mathematical principles.

The implementation decodes FP32 sign, exponent and significand bits once,
truncates to the quarter grid, and ORs the discarded-bit sticky flag into the
low bit. Admitted bases are[-125,120]; nonfinite/out-of-range sources reject.
There is no per-value floating multiply, division or square in that conversion.
Subsequent G32 factor selection uses integer maxima/comparisons. Integer
midpoint comparisons recover FP4 codes, and signed integer RNE shifts recover
POT5 and the fine reference. Direct original-source tie rules are preserved.

The carrier only supports specified queries. It is not a lossless replacement
for arbitrary activation values or vector-unit inputs. A known dyadic INT8
plus one continuation bit also cannot automatically service every new FP4 tie
rule: tests exhibit a boundary whose exact and above-boundary sources need
different FP4 decisions despite identical dyadic continuation records.

## Actual replay and limits

The fixed [parent sources](2026-12-06-microscale-generative-sources.md) supply
336 entries: SANA post-F2 coefficients on two exploratory inputs and four
sampled BF16-exact rows per LTX projection call at three steps of one old video
trajectory. Every original source/container identity is checked. The comparison
borrows each verified binary base from the direct reference; the scale observer
is not replaced or credited as eliminated work.

All89063424 candidate/reference code values match. The two selectors match on
247808 group decisions, with identical score and uncertainty-margin identities.
No receiving GEMM chooses a mode or runs in this replay. A full111-test suite
also covers every factor/midpoint with neighboring FP32 values, exhaustive
finite BF16 bit patterns in three admitted domains, a half-grid counterexample,
subnormals, zeros, tails and explicit invalid-domain rejection. The
[evidence capsule](statistics/2026-12-06-quarter-lattice-queries/README.md)
preserves all identities, summary, provenance and log without source-array copies.

The reference deliberately executes direct and shared graphs for verification.
Consequently, its CPU runtime is not a single-decode deployment benchmark or
hardware-energy measurement. The service decomposition permits one full-source
conversion followed by integer candidate queries, but still requires two
candidate evaluations, score tables/reductions and metadata/buffering. The old
three encoding visits did not prove three physical SRAM reads, so no3x physical
speed or energy reduction follows from this equivalence.

A physically packed K256 carrier would contain320B before its header, while
the NumPy INT16 container uses512B. Holding both selected-candidate code streams
can be a different storage point. Source ranges must still be observed before
encoding, with their raw-input hold/ports charged. The original source format
must remain available to unrelated consumers. A complete shared frontend and
charged dataflow remain the next implementation gates.
