# Scalar-generated INT4 codes on a learned normalized receiver

The replay uses 48 archived ConvNeXtV2 fc2 feature rows and the
matched learned N128 by K768 affine receiver. All input lanes are
quantized to signed INT4, with codes from -7 to 7. RMS normalization
with positive epsilon is imposed after the affine receiver.
The [previous ray-alignment test](../2026-12-16-receiver-ray-alignment/README.md)
changed only a proof scale. This test changes both the integer
code and the scale used to decode it.

## Code selection

For each nonzero source lane, its integer code changes at seven
inverse-scale thresholds. The sweep visits every induced
nearest-even code state, including mixed tie states. For an
input or column-weighted least-squares objective, scalar
nearest rounding is separable at each fixed scale. Refitting
the scale for each code in the family therefore gives the
global optimum for that diagonal metric.

The receiver oracle maximizes the cosine of the augmented
affine RMS vectors over the shared scalar-generated code family.
It fits a positive decode scale in the closed interval
from peak/112 to twice peak for each candidate. The derivative
with respect to that scale has an affine numerator, so only
the endpoints and any interior maximum are evaluated. This
oracle uses the full affine reference output. Its objective is
the augmented cosine, and the reported error is the visible
RMS readout error. The global search does not cover arbitrary
integer code assignments in the learned metric.

A separate short menu considers encoding steps of 4/8 to 8/8
times the peak-covering linear step before fitting the decode
scale in the input or diagonal column metric. The shared
power-of-two receiver control chooses from five peak-relative
steps with the full reference. Per-K256 controls either use the
original covering power-of-two step or refit each of the
three blocks independently under the diagonal metric.

## Results

Each count is out of 48 complete source rows. The last two
solutions round only the *decoded* scale after code selection
to a three-bit binary significand with a separate exponent.

| Candidate | Scales per row | Median visible RMS | At most 1/16 | At most 1/24 |
| --- | ---: | ---: | ---: | ---: |
| Covering power of two per K256 | 3 | 0.08769 | 1 | 0 |
| Peak-covering linear shared step | 1 | 0.09093 | 2 | 0 |
| Shared input least-squares optimum | 1 | 0.06624 | 19 | 2 |
| Shared column-weighted short menu | 1 | 0.06398 | 21 | 1 |
| Shared power-of-two receiver menu | 1 | 0.06573 | 19 | 1 |
| Independent K256 input least-squares optimum | 3 | 0.05707 | 32 | 2 |
| Independent K256 column-weighted optimum | 3 | 0.05728 | 33 | 1 |
| Shared full receiver oracle | 1 | 0.05726 | 35 | 3 |
| Independent K256 input optimum, three-bit scales | 3 | 0.05895 | 31 | 2 |
| Shared full receiver oracle, three-bit scale | 1 | 0.05774 | 34 | 2 |

No candidate passes 1/32 or 1/64. At 1/16 the full shared oracle
and independent input optimum both pass on 31 rows. Four pass
only with the shared oracle and one only with independent scaling.
The input and column-weighted five-point menus both pass on 21
rows before scale rounding and 22 after three-bit rounding.
Column energies alone show little advantage over ordinary
input least squares on this panel. The shared oracle shows
the possible benefit of a receiver-aware selection when only
one scale is carried across K blocks.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49862256159)
visits 145,935 code states and checks 124 small exhaustive
controls. [Run 1](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49861575850)
adds the shared-code sweep. [Run 2](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49862034149)
adds scale field rounding and the input short-menu control.
The final run adds independent K256 search. Complete logs and
row statistics are bound by the [archive index](index.json).

The shared oracle is an offline reference, with selection and
format-conversion costs outside the measured quantities. A
common activation scale permits deferring that factor until
after K reduction in exact arithmetic. A hardware comparison
must account for any distinct weight scales, intermediate
rounding and partial-result service. This replay measures
neither native execution nor energy or task accuracy.
