# The exact price of sharing a rounding decision in im2col

The [source selection comparison](../2026-12-16-conv-shared-source-decisions)
compared independent window prefixes with optimal subsets of
shared source positions. An exact shared subset can beat an
independent prefix because the decision families differ. This
follow-up computes the exact independent optimum to isolate the
cost of imposing consistency. It uses the same archived
activations, synthetic exact filters, 32-lane signed coefficient
intervals, INT4/INT8 powers-of-two scales, ReLU receivers, tolerances
and matrix issue cost.

With independent copy decisions, each of the four spatial output
sites has nine tap choices. The receiver acts per site, and the
infinity-norm error target is the conjunction of all coordinate
checks. Each constraint uses only the choices of its own site.
All independent choices can therefore be optimized by four
separate enumerations of 512 subsets. This holds for both the
separate preactivation/error interval guarantee and the realized
receiver tolerance. Sharing decisions for repeated copies joins
the sites through equality constraints. It can reduce the maximum
saved issues for the same tolerance.

## Results

| Receiving model | Settings with strict cost from sharing | Sum of additional modeled issues with sharing |
| --- | ---: | ---: |
| Separate interval guarantee | 394 / 1,024 | 2,521 |
| Realized error | 469 / 1,024 | 3,497 |

The sums cover repeated case, receiver and tolerance settings.
At INT8 and ordinary ReLU tolerance 1/64 over 64 cases the two
optima are:

| Receiving model | Independent decisions | Shared decisions |
| --- | ---: | ---: |
| Separate interval guarantee | 3,660 | 3,828 |
| Realized error | 2,339 | 2,369 |

In the largest certified witness, LTX capture
`["LTX-256/9", 0, 1, 2, 2, 768, 256]` with a positive
filter, INT4, and ordinary ReLU tolerance 1/64, independent
selection allows 12 narrow copies. Shared selection allows none.
For the realized comparator, the largest difference is 28
versus zero in a signed INT4 SANA case at threshold tolerance
1/32. The two exact optima distinguish loss from the sharing
constraint itself from loss due to a fixed issue order.

The objective counts matrix issues only. The independent
choices can share candidate statistics and scale records when
the source, format and scale rule coincide. Scaling lookup
and separate per-copy decisions must then be supported by the
feeder. Physical storage, service, and selector latency or
energy are outside this result. A cross-site receiver or a
global traffic/storage budget can also invalidate the window
decomposition.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49726798759)
independently reconstructed the prepared taps and checked
all candidate optima using linear receiver inequalities. The
[archive index](index.json) pins inputs, prior owner decisions
and log provenance.
