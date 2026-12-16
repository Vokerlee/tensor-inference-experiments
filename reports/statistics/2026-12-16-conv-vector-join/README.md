# Signed error composition through a convolution and vector join

This replay takes the fixed hardware implicit im2col and Winograd
F(2,3) precision menus from the [pooled convolution study](../2026-12-16-conv-pooled-error-service).
The 16 four-tile SANA/LTX cohorts use captured activation patches,
synthetic filters and INT8 prefixes. Both lowerings produce the same
exact spatial reference on the archived integer lattice. Each branch
passes through ReLU. A vector join applies fixed coefficients
(+1,+1,+1,+1) or (+1,−1,+1,−1) to the same coordinate of the four
branches. The join is followed by a second ReLU. These are declared
receiver controls and do not claim to be native layers of SANA or LTX.

Compare the following bounds on error at the final receiver.

1. Sum the archived absolute error bounds of the four branches.
2. Keep signed intervals per coordinate through the join. Propagate
   intervals from the archived per-panel rounding-error enclosures
   and intersect each branch interval with its absolute bound.
3. Apply the ReLU difference enclosure at the joined vector before
   taking the maximum over its coordinates.

The interval for a ReLU difference is exact over independent scalar
reference and error intervals. Independent branch boxes can lose
correlations, including those from common weights. The exact-error
control evaluates the realized output change for each sequence.
For all four tests, the tolerance is 1/64 of the same receiving scale
within a comparison. The readout scale is the maximum of a fixed
floor and the infinity norm of the exact final output. Compare the
supplied exact scale to a lower bound from 32-lane input moment
statistics and static coefficient extrema. Dividing by the lower
bound gives a conservative test against the same receiver contract.
All normalization and support arithmetic is replayed offline.

## Results

A time improvement counts an earlier optimum within the same menu,
layout and service setting. The time cut is the end of the last
producer vector. The common drained readout and any certificate
acquisition and comparison are outside this time cut.

| Join and scale | Coordinate test improves scalar | Terminal ReLU improves coordinate | Receiver test matches exact-error optimum |
| --- | ---: | ---: | ---: |
| Sum, lower bound | 3/32 | 0/32 | 13/32 |
| Sum, supplied exact | 4/32 | 0/32 | 6/32 |
| Contrast, lower bound | 0/32 | 0/32 | 8/32 |
| Contrast, supplied exact | 0/32 | 0/32 | 0/32 |

The largest difference is 357 to 345 model slots for the additive
LTX-128/9 case with a conservative scale. Both optima alternate
Winograd and im2col. Using the realized error gives 335 slots.
The 12-slot difference is the break-even additional cost for an
identical serial monitoring tail applied to all compared schedules,
assuming the refined certificate is available at the time of choice.
A monitor that occupies shared producer resources requires a
separate service replay.

In the additive control, the full terminal ReLU bound and signed
coordinate bound admit exactly the same configurations, with
6,456 admitted under conservative scale versus 5,524 for the
scalar test. In the contrast control all three certificates admit
the same 454 configurations, even with the supplied exact scale.
The contrast's exact-error control accepts 42,661 of the 42,849
candidate sequences under exact normalization. This gap motivates
testing relational bounds that preserve shared coefficients or
admission with finer local activation state. The present
comparison does not attribute the entire gap to a particular
lost dependency.

The independent checker reconstructs moment boxes directly from
the coefficient extrema, uses corner evaluation for the ReLU
difference, verifies 2,025 finite interval pairs and checks
85,698 join/sequence combinations and 85,698 service replays.
It retains separate scalar dependency-graph schedule evaluation.
The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49751659344)
and [archive index](index.json) bind reproducible sources and
results. These are architectural model slots and numerical
bounds on the declared readout.
