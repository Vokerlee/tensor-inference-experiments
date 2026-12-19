# Causal mass and finite certificate state on captured attention rows

## Protocol

Transfer the [online numerator test](../2026-12-20-online-softmax-numerator/README.md)
to the 48 stored probability/value rows of the existing
[selective attention replay](../2026-12-16-attention-selective-precision/README.md).
Use exactly the archived K64, nearest-even four-bit encoding, signed
centered value enclosure and tolerance denominator 64. Use both captured
resolutions, original key order, and all 64 value coordinates. These
are post-softmax probabilities and represented values. Treat them as
weighted numerator inputs for a data-dependent tolerance based on
seen mass. Do not infer native logit arrival or original online rescaling.

Compare a local-mass rule, a running triangle bound, a signed box
with seen mass, and the original signed rule with revealed total mass.
For finite state use per-coordinate interval endpoints rounded
outward to signed 16-bit integers. Use 8-bit endpoints as a stress
control. Choose the grid from a predeclared upper probability mass
of two and the value table's maximum absolute entry. Audit the
mass contract before evaluation and never use the observed row's final
mass for its grid. The grid scale is fixed for the value table and
receiver tolerance. Compare nearest rounding as an unsafe
enclosure control and count separately any lost interval containment
and actual output violations.

Predict that the known-total-mass control reproduces the earlier
22,369 accepted positions. Require exact receiver verification at
each admitted prefix and at completion for each safe causal rule.
Check whether the signed composition still matters after the
loss of future mass information, and what precision is needed to
represent its state without erasing any observed advantage.

## Results

The known-mass control exactly reproduces the 22,369 accepted
positions. All safe causal policies satisfy the modeled tolerance
when checked on exact products at each accepted prefix and at the
row output.

| Policy | Positions at 4 bits | Uncontained prefixes | Observed final violations |
|---|---:|---:|---:|
| Local tile mass and bound | 10,557 | — | 0 |
| Shared seen mass and triangle bound | 21,872 | — | 0 |
| Shared seen mass and signed bounds | 22,064 | — | 0 |
| Signed with revealed total mass | 22,369 | — | 0 |
| Signed outward 16-bit state | 22,128 | 0 | 0 |
| Signed outward 8-bit state | 19,484 | 0 | 0 |
| Signed nearest 8-bit control | 21,936 | 32 | 0 |

The main gain comes from using the row's accumulated eligible mass
and sharing its budget across tiles. Preserving signs adds 192
positions over the shared triangle rule. A 16-bit interval pair per
coordinate occupies 256 B for 64 coordinates. Eight bits uses
128 B, but the outward widening reduces the count by 2,644 versus
16 bits. Nearest rounding loses the enclosure on 32 prefixes.
Zero sampled violations for that control do not certify its arithmetic.

The outward 16-bit policy can admit more positions over a whole
row than its exact-box greedy counterpart by rejecting an earlier
tile whose commitment blocks a later one. At any identical prefix
and decision its box is conservative. The known-mass greedy control
also performs worse than the seen-mass greedy policy at resolution
512 despite more lookahead. Neither observation makes the weaker
certificate or the weaker information set dominate. The policies
can choose different sequences. A rigorous estimate of the value
of more information should compare constrained optimal plans.

The 256 and 128 B counts cover only endpoint storage. They exclude
the mass and scale, value summaries, three residual reductions,
staging and downstream accumulation. The interval evaluation
uses integer lattice arithmetic before outward storage. The
captured inputs are post-softmax, and the experiment withholds
future mass from the rule for the purpose of testing the contract.
It supplies neither pre-softmax availability nor a wall-clock cost
for preparing the metadata.

## Reproduction

Run `python3 scripts/compare_attention_prefix_mass.py` from the repository root.
[result.json](result.json) contains all 48 checked selections.
[Hosted run 50540344859](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50540344859)
uses [source 3d10a5dd](https://github.com/Vokerlee/tensor-inference-experiments/tree/3d10a5ddff61d759a54d66a0c05dcdfeeacea63a).
