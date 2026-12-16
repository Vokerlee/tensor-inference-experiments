# A compact numerical guard for common attention packet paths

This diagnostic reuses the [joint packet study](../2026-12-16-attention-joint-packets/README.md)
and its 12 selected two-query pairs, each at three matrix service
rates. A common path uses BF16 around a single contiguous run
of FP8 packets, with an all-BF16 fallback in the menu. Both rows
use the same spans and formats. There are 26 candidate paths for
each pair and rate. A path is admissible when its computed error
bound holds for both rows against the same matched wide
reference and allowance as the prior study.

The scalar guard reduces FP8 quantization residuals over a
packet to mass, absolute mass and centered squared norm. The
value operand supplies compact profiles for each aligned FP8
span. The range variant uses maximum absolute value and residual
absolute mass. The simple moment variant uses scalar maxima of
the receiver mean and centered dispersion. The common-center
variant carries signed residual mass between packets. The
two-direction variant fits each packet mean to a common center
and a scaled direction, using a dyadic coefficient rounded to
sixteenths. It charges the fitting remainder outward and checks
the common contributions with a two-dimensional convex hull.
The grouped variant takes the minimum bound over these controls
and over the same bounds after subdividing packets into 32-key
groups. Its groups use the residuals of the original packet
quantizer at the original scale.

The independent checker rebuilds the operand codebooks,
receiver moments and candidate menu. It verifies the hull
support against every receiver coordinate and checks all
9,360 compact bounds against the exact product on represented
operands. Full per-coordinate signed intervals on packets and
on 32-key groups are included as stronger observation controls.
An exact receiver checks every candidate as an offline reference.

## Guaranteed switches under the declared service model

The common candidate uses one resident panel at a time for
both rows. A fixed issue interleave and a verified shared-link
schedule give its completion time. The comparison uses the
minimum-issue fallback's archived **fixed partitions** as an
input, with a cheap lower bound from their issue count,
distinct panel identities, cold startup and terminal return.
A switch is guaranteed faster when its completion plus charged
observation delay falls strictly below that bound. The fallback
may use its own best order for those partitions.

| Numerical check | Admitted paths across 936 comparisons | Guaranteed switches, zero delay | Guaranteed switches, 64 ticks |
| --- | ---: | ---: | ---: |
| Scalar range | 624 | 4 | 4 |
| Scalar moment | 633 | 5 | 5 |
| Common center or two directions, each | 633 | 5 | 5 |
| Best scalar bound with 32-key groups | 702 | 5 | 5 |
| Full signed intervals, packet | 708 | 5 | 5 |
| Full signed intervals, 32-key groups | 828 | 9 | 8 |
| Exact receiver error | 936 | 13 | 12 |

These are counts across sampled pair/rate combinations. The
same pair and path repeat at multiple service rates. Grouping
adds admissible paths without adding a certified switch at
zero delay for the scalar checks. At 128 ticks of observation
delay the scalar moment and grouped controls certify two and
three switches respectively. Collapsing the coordinate-wise
bounds to scalar maxima loses opportunities even when all
these compact bounds remain valid.

For head (5, 0) at resolution 512, queries (1, 3), allowance
denominator 64 and four matrix ticks, the simple range check
already certifies a six-panel shared path at 804 ticks. Its
fixed-partition fallback lower bound is 1,038 ticks. The prior
joint replay separately established the same lower bound over
all admissible locally minimum-issue plans in this case.
The guard needs no product of the residual with every value
coordinate to certify this path. Full signed intervals from
32-key groups also admit paths outside the earlier packet-level
signed guard. That changes the certified admissible family at
the same numerical tolerance.

The receiver summaries in this experiment are prepared on the
archived represented value operand before search. The six heads
carry 54 packet profiles or 198 additional group profiles.
Evaluating residual reductions for every candidate FP8 window
visits 11,580 probability symbols summed across one row per
head, including overlap. The largest two-dimensional hull has
nine vertices. The observer-delay sweep is a modeled charge,
separate from implementing the metadata, quantization probes,
reductions and fallback. An already paid observation may
delay a rejected fallback. Unconditional non-regression needs
a concurrent observer or proven slack to pay for that work.

The [packet-only audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49843631470)
and [grouped audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49844248511)
retain both comparisons. The [archive index](index.json) binds
the expanded run to model inputs, scripts and audited results.
