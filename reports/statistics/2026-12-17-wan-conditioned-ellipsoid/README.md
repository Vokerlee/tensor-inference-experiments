# Directional error bounds at an RMSNorm receiver

This replay tests whether signed information about a low-precision
residual can make a deterministic error test useful. It uses the
archived Wan temporal-contrast operands from the
[protected-output experiment](../2026-12-17-coordinate-protection).
The pair represents the same underlying convolution and temporal contrast.
The replay preserves the preceding experiment's route-specific source
and weight scaling and its common absolute RMS criterion. The 48 cases
for each hardware lowering include four operand formats and both choices
of an exact N128 panel. The rest of the output comes from the original
narrow calculation. This is a diagnostic RMSNorm receiver on the archived
signals. It does not evaluate Wan task quality.

Let \(W\) be the map from the encoding residual \(e\) to the
unprotected N128 output panel. Start with the total energy of \(e\)
and observe its signed projections on the leading \(r\) right singular
vectors of \(W\). These observations fix the corresponding output
components. Their squared source coordinates are subtracted from the
energy budget before bounding the rest of the residual. Three tests
use the same observations.

- The anchor test uses the wide panel and an upper bound on the total
  output error energy.
- The sphere test adds the known narrow candidate norm to the same
  total-energy bound.
- The cone test uses the signed output component and the remaining
  singular values. It maps the unobserved residual ball into an output
  ellipsoid and tests its containment in the angular acceptance cone
  centered on the augmented candidate.

The angular metric includes the shared RMSNorm epsilon coordinate.
Its chord bounds the visible output RMS. When an ellipsoid is outside
the cone, the feasible trust-region value can witness that the evidence
is insufficient for this angular guarantee. The witness is in the
real-valued outer model. It need not preserve native encodings or violate
a test that bounds only the visible coordinates. The reported decisions
are binary64 diagnostics with a numerical margin.

## Observed passes and minimum sufficient rank

The table gives the number of cases within each absolute visible RMS
budget. The other columns count those cases for which each test finds
a sufficient rank from the tested grid. The last column belongs to the
cone test.

| Lowering | Budget | Observed passes | Anchor | Sphere | Cone | Cone with fewer than 128 projections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Implicit im2col | 1/8 | 24 | 22 | 24 | 24 | 2 |
| Winograd | 1/8 | 24 | 24 | 24 | 24 | 9 |
| Implicit im2col | 1/16 | 13 | 7 | 13 | 13 | 0 |
| Winograd | 1/16 | 24 | 19 | 24 | 24 | 0 |
| Implicit im2col | 1/32 | 2 | 0 | 2 | 2 | 0 |
| Winograd | 1/32 | 9 | 0 | 8 | 9 | 0 |

At 1/64 and 1/128 neither route has an observed pass. At 1/16, the
cone and sphere first succeed at full rank for all 37 passes. For
every one of those 37 cases, there is a feasible real-valued cone
violation at rank 120. At 1/8 the least successful ranks of the cone
and sphere coincide across all cases. The additional cone admission at
1/32 uses full rank. So the retained directions and signed output
error yield one effect beyond the posterior error ball at these budgets.

Full observation uses 1,179,648 dense source products with the im2col
map and 884,736 with the Winograd map, equal to the respective logical
products of one unprotected output panel. Rank 120 already costs 93.75%
of those panel products before the observer's reductions, output rotation,
and cone solve. Both candidate-conditioned methods run after the narrow
output. Any replay still requires wide source availability and a legal
schedule. These are counts of operations for a dense implementation and
give no hardware cycle or energy measurement.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50119256534)
checks 900 independent one-dimensional segment cases. All 96 visible
receiver errors match the preceding archive exactly. The first snapshot
reached JSON serialization and failed because a comparison returned a
NumPy boolean. The second snapshot fixes serialization and checks the
ordering of feasible witnesses and admissions across ranks. The
[index](index.json) binds the source, complete logs and final report.
