# Precision decisions: missing information versus conservative certification

A complete small integer example separates two causes of rejected low-precision
work: indistinguishable states requiring different actions, and a conservative
error bound despite sufficiently informative observations. This is a finite
diagnostic and reusable evaluation tool, not a new inference optimization.

## Declared problem

Enumerate every four-coordinate input from
`{-16,-7,-3,-1,0,1,3,7,16}/16`: 6561 states. The fixed two-output matrix has rows
`[1,1,1,1]` and `[1,-1,2,-2]`. Actions use symmetric 2/3/4-bit nearest-even
quantization with the smallest covering power-of-two scale, floored at 1/16,
or an exact fallback labelled 16. The absolute output L2 budgets are 1/16,
1/8 and 1/4. All products, rounding and comparisons use exact integers.

The abstract action costs are the labels 2,3,4,16. They are neither physical
energy nor native systolic throughput. The fallback is exact only on this
declared domain/reference. Output errors are not assumed monotone in bit-width.

For each available observation, the evaluator chooses the cheapest action
safe for every enumerated state sharing that observation. Comparators include
no input information, the exact value histogram, that histogram plus one or
two ordered coordinates, and the complete input. The histogram represents
an information ceiling for permutation-invariant statistics; constructing a
hardware histogram is not proposed or treated as free.

The bound control multiplies squared input-residual norm by 10. The matrix's
output Gram matrix is exactly diagonal with entries 4 and 10, so this is its
exact squared operator norm. A valid global operator bound can still be loose
for a particular residual.

## Complete-domain results

Costs below are integer sums over all 6561 states, before observer overhead.

| Absolute output budget | Best fixed action | Complete-input oracle | Best histogram policy | Operator-norm bound policy |
|---|---:|---:|---:|---:|
| 1/16 | 104976 | 67692 | 74338 | 74338 |
| 1/8 | 104976 | 54820 | 74338 | 74338 |
| 1/4 | 104976 | 25004 | 38460 | 66202 |

At the first two budgets, the norm-bound policy already attains the best safe
histogram-policy cost. Better processing of the same histogram cannot recover
the remaining oracle gap on this domain. At the third budget, information
restriction and certificate conservatism both contribute: their cost gaps are
13456 and 27742, respectively.

More observation does not necessarily change a decision: adding the first
coordinate leaves the strict-budget cost unchanged at 74338. Adding the first
two lowers it to 74148. These are properties of the constructed case, not a
general claim about the usefulness of particular activation statistics.

## Independent replay and limits

The [complete evidence capsule](statistics/2026-12-10-decision-information/README.md)
contains every input, reconstruction, scale, reference, error, residual and
selected action, together with executed-source hashes and resource receipts.
An independent standard-library auditor uses rational rounding and set
intersections, imports no producer or policy evaluator, and verifies all
26244 state/action pairs and all 18 decision arrays. It also checks the exact
decomposition of the available action-cost gap into information restriction
and certificate conservatism.

The observation-intersection construction is elementary; information limits
are established subjects in [optimal recovery](https://doi.org/10.1016/j.jco.2024.101841).
No new general theorem, unseen neural-input guarantee, finite-word hardware
certificate, task-quality result or energy saving is claimed. Actual observation,
buffering, metadata, switching and system costs remain to be paid for any
deployed method. The tool helps locate a limitation before designing that method.
