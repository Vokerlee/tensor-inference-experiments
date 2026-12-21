# Error guard states at the F(2,3) inverse

The [paired tile study](../2026-12-21-paired-winograd-tile/README.md)
uses an exact Winograd inverse and combines
five triples into ten forms plus one singleton.
This control separately studies the information
needed to bound errors when each of the sixteen
original plane reductions can be exact or
incur a prescribed absolute error radius.
The ordinary linear inverse uses two outputs
along each axis. We enumerate the four
coordinatewise bounds on its output errors.
When errors range independently in symmetric
intervals these are tight individual bounds.
The control does not measure a trained model.

With equal nonzero radii, the absolute inverse
columns have nine distinct signatures.
Their count-tuples have 6,480 possibilities
but there are only 1,140 distinct four-output
profiles. With fixed plane radii
`2 ** ((row + column) % 3)`, there are
9,304 profiles. Thus fixed-width full-profile
records need eleven and fourteen bits per
independent lane, respectively, versus sixteen
bits for the original mask. This is a label
bound. It does not specify a cheap ranker,
decoder or transport implementation.

A fixed common threshold tests whether all
four bounds pass, in units of the uniform
plane radius. We find the exact minimum
streaming state by grouping reachable partial
profiles with identical decisions for all
possible remaining flags. Independent suffix
truth tables check selected cuts for thresholds
0, 2, 4, 7 and 9.

| Threshold | Peak states, row-major | Peak states, largest support first |
|---:|---:|---:|
| 0 | 2 | 2 |
| 2 | 25 | 15 |
| 4 | 61 | 26 |
| 7 | 24 | 18 |
| 9 | 1 | 1 |

A threshold-four decision takes six or five
bits at its peak cut, depending on order.
It provides one predicate and cannot supply
the full profile. These are candidate flag
orders, separate from the paired tile's
physical K issue calendar.

The eleven paired observations preserve
the exact inverse. They do not determine
which original reductions are odd. Each
of five disjoint triples has one free parity
when its two returned parities are fixed.
The hosted enumeration covers all 2,048
paired parity patterns. A largest pattern
contains 31 distinct guard profiles, so a
fixed exact profile summary needs five
additional side bits in the worst case.
For a fixed threshold, a parity pattern can
contain both passing and failing profiles.
There are 1,840 such patterns at threshold
four.

Separately, when rounding each original
reduction directly to an even integer with
nearest-even, one triple has paired returns
`a = p0 + p1` and `b = p3 - p1`.
The original rounded result can be rebuilt
from these and the residue of `p1` modulo
four, because the rounder commutes with
translation by four. For `a = b = 1`,
all four residue classes give different
rounded output pairs. Thus two phase bits
are necessary for this isolated triple in
the worst case. This is distinct from
recording only odd or even status for a
conservative error bound.

```sh
python3 -B scripts/check_winograd_inverse_guards.py --output /tmp/winograd-inverse-guards.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50829543418)
at `3b6aee10a77ccf71127d3586eeb9b196b3f4aa26`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
