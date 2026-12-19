# Choosing precision before and after placement

## Predictions fixed before execution

Extend [the two-receiver experiment](../2026-12-19-format-and-last-read/README.md)
with 768 positive BF16 lanes taking the values 1 or 129/128 and all-one
weights. The ReLU bias remains 771 and the absolute tolerance is 1/4.
Every lane has the same unit-scale E4M3 code. The exact narrow error is
expected to be at most 1/4 if at most 416 lanes round downward. A maximum
should separate the constant exact row from the rest while failing to
distinguish eligible and ineligible rows with the same nontrivial maximum.
Check at the boundary, reordering held rows without changing their counts.

Freeze an early decision after 512 source lanes. Construct two completions
with 350 elevated lanes in the shared prefix and 66 or 67 in the suffix.
No safe narrow decision for both is expected at this deadline.
Compare fixed BF16, a range observer, an ingress count with exact fallback,
and pre- and post-layout oracles. Price layouts per one source operand
whose prepared representation is reused by the modeled inverse schedule.
Test whether an exactly reversible restricted-alphabet representation
can remove layout timing dependence in this domain. The suite is
synthetic. Compare declared resource prices only, without an estimate of
the frequency of these rows in a neural network.
