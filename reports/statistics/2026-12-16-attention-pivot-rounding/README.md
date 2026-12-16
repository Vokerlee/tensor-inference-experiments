# Mass and value-direction constraints in low-bit probability rounding

The experiment reuses the [audited DINOv3 probability and value cases](../2026-12-16-attention-value-certificate/README.md).
Only the probability codes change. Probabilities after softmax,
captured FP32 values, and the original physical key order stay
fixed. The four methods use the same unsigned 4-bit or 8-bit
uniform grid with a power-of-two step per physical K64 or K256
tile. Each setting has 48 saved query rows and all 64 receiver
coordinates. The allowance is the same input-derived absolute
tolerance \((\sum_i p_i)\max_{ij}|v_{ij}|/k\).

## What is conserved while preparing the codes

Nearest-even is the scalar control. Prefix rounding feeds back
the residual in original key order, keeping the total mass error
within half a code step per tile. Tag prefix uses one feedback
state per median value group. Membership is taken from the
maximum-variance value coordinate of that tile. The tag does
not change the issued key order.

The pivot method retains at most two unresolved code addresses
between inputs. While a third is present, it adjusts the three
fractional increments along a direction that preserves both
their sum and their value-coordinate moment. It commits at least
one code at a boundary. At the end it rounds the remaining mass
and chooses the corresponding adjacent codes that minimize
centered pivot error. This bounds the number of uncommitted
codes. It does not bound the age of an unresolved address or
the buffering needed by a consumer that requires in-order
retirement. Exact division and boundary comparisons are also
part of its preparation cost.

A separate certificate uses the observed dot product of the
probability residual with the selected value coordinate. For
each receiver coordinate it projects out the constant and pivot
directions, bounds the remaining product by centered energies,
and intersects with the previous tile enclosure. For pivot
rounding the pivot dot error is determined by the final residuals
of the live variables. Applying this same certificate to the
other code methods requires an extra scalar dot product. The
projection moments of the value matrix can be reused across
query rows.

## Preserving one direction does not improve the full output here

At 4 bits the observed admissions below check all 64 output
coordinates, before any admission-certificate conservatism.

| Key tile | \(k\) | Nearest-even | Prefix | Tag prefix | Pivot rounding |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 64 | 38 | 43 | 42 | 37 |
| 64 | 128 | 23 | 28 | 27 | 23 |
| 256 | 64 | 27 | 33 | 33 | 26 |
| 256 | 128 | 20 | 23 | 23 | 17 |

For four bits, all four code methods and both enclosures certify
16 rows out of 48 at each of the three tested tolerances for
either key width. At K64, pivot rounding has a larger actual
worst-coordinate error than natural-order prefix rounding in
29 rows, a smaller error in three, and ties in 16.
At K256 it is larger in 30, smaller in two, and ties in 16.

For the K64 eight-bit case with \(k=256\), ordinary centered
moments certify 27 rows for nearest-even and 18 for pivot
rounding. The affine projection certificate improves those counts
to 30 and 22 respectively. Exact replay passes all 48 rows in
both cases. Thus the projection can improve a bound for a
given encoder, while preserving that same direction during
encoding changes the actual error in the other coordinates.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49828734693)
reconstructs the boundary events using two-equation solves,
checks legal adjacent codes and mass constraints, and verifies
49,152 exact receiving error coordinates and enclosures.
The [archive index](index.json) binds the captured inputs and
per-coordinate digests. The replay covers local attention
quality. Observer cost, model-task accuracy and device
timing or energy were outside the experiment.
