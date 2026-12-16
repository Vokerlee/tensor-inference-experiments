# How much price information is useful for a convolution schedule?

Start with the [matched im2col and Winograd price study](../2026-12-16-conv-release-overhead-budgets).
All schedules preserve the certified numerical masks, fixed tile
order and warm-source resource contract. A plan chooses a path and
coarse or refined result lifetime independently for each of four
tiles. Before the cohort begins, its incremental reservation price
is either 0 or 4 slots and its serialized partial-release price is
0, 1 or 4 slots. These six synthetic regimes are stable across the
cohort and can be unknown to its controller.

The whole-result reference is the best coarse schedule. An eligible
library policy must never finish later than this reference in any
of the six regimes. Its regret in a regime is the excess time over
the exact optimum for that regime. The controller minimizes the
largest such excess. An arbitrary one-bit report can select either
of two precompiled schedules. The fixed predicates signal whether
the reservation or release price is nonzero. A paid report uses one
serial slot before acquisition and can be skipped.

For a proposed regret bound a schedule covers only regimes where
both the regret bound and the whole-result deadline hold. An
unrestricted controller's minimum menu size is an exact set cover
of the regime set by these coverage masks. A fixed report must
assign a covering schedule to every report cell. The independent
checker enumerates schedules using six scalar dependency graphs,
computes all pointwise optima, then verifies each proposed menu and
its minimality with separate reachability on subsets of regimes.

## Results

The grid has 96 combinations of 16 four-tile cohorts, two base
service profiles and three capacities. In 63, a single static
schedule attains every regime's optimum. Those are exactly the
combinations with no gain from even the zero-cost lifetime
refinement. The audit uses that prior certificate to close them.
The other 33 have strict worst-regime regret for any single safe
schedule.

| Report available before the cohort | Cases improving on the best safe static schedule |
| --- | ---: |
| Arbitrary free one-bit report | 33 |
| Free flag for nonzero partial-release price | 30 |
| Free flag for nonzero reservation price | 4 |
| Arbitrary one-bit report costing one front-end slot | 4 |

For zero regret in every regime, 29 cases need exactly two
schedules and four need exactly three. The remaining 63 need one.
In an LTX-128 cohort at 11,264 bytes the safe static plan has
worst regret of six modeled slots. The partial-release flag
eliminates it for free. Paying one slot does not improve the
robust objective because the whole-result deadline is tight in
the positive-release-cost regimes. In another service profile
at the same capacity and cohort, three schedules are needed for
zero regret. A free arbitrary bit reduces worst regret from
seven to two slots and the paid bit reduces it to three.

These bounds are for a report acquired before warm input service
and cohort-wide scenario prices. They do not predict the accuracy
or cost of a physical observer or imply that an arbitrary favorable
partition can be measured by a hardware flag.

The [verification record](index.json) binds frozen source and retained
records to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49745287167).
