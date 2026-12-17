# Signed residual moments at a normalized vector join

This replay uses the 105 regions from 20 LTX-Video decoder
convolutions in the [preceding contrast experiment](../2026-12-17-ltx-normalized-contrast).
The paired implicit im2col and spatial Winograd F(2,3) candidates
retain the original INT8 codes and FP32 outputs. They have the same
FP64 spatial reference. The horizontal and temporal joins are diagnostic
differences after RMSNorm or RMSNorm followed by SiLU.

## Error after the join

At a fixed candidate, each RMSNorm Jacobian has a diagonal baseline
and a rank-one radial correction. The optional pointwise SiLU derivative
scales the rows. For the joined response, write the tangent error as
\(b+Ua\), where \(b\) is the baseline error difference, the two columns
of \(U\) are the signed radial output directions, and \(a\) holds the two
radial projections of the incoming errors. Given the baseline energy,
two more signed projections \(U^{\mathsf T}b\) recover the mixed term
in \(\|b+Ua\|^2\). The four linear directions were numerically independent
on all 13,440 paired-edge/receiver evaluations. The check rejects
directions with a normalized orthogonal remainder below \(10^{-8}\).

Each bound adds the same quadratic Hessian remainder on the two
branches. The version without the mixed term adds \(\|b\|\) and
\(\|Ua\|\) separately. The signed version first reconstructs the tangent
norm. Both use exact retrospective preactivation residual information.
The prior guard uses the previous separate and paired error envelopes
at the observed input radii. All comparisons use the same relative RMS
contract at the receiving contrast.

| Route and diagnostic receiver | Observed passes at 1/64 | Prior guard | Without signed mixed term | Signed |
| --- | ---: | ---: | ---: | ---: |
| im2col, RMSNorm horizontal | 48 | 5 | 15 | 44 |
| Winograd, RMSNorm horizontal | 41 | 0 | 4 | 40 |
| im2col, RMSNorm temporal | 14 | 4 | 8 | 13 |
| Winograd, RMSNorm temporal | 4 | 0 | 0 | 3 |
| im2col, RMSNorm and SiLU horizontal | 26 | 0 | 6 | 16 |
| Winograd, RMSNorm and SiLU horizontal | 23 | 0 | 1 | 5 |
| im2col, RMSNorm and SiLU temporal | 10 | 0 | 4 | 8 |
| Winograd, RMSNorm and SiLU temporal | 0 | 0 | 0 | 0 |

The signed guard retains all admissions of the prior guard on the tested
budget grid. Neither route has an observed pass at 1/128 or tighter in
this corpus. Outcome counts describe these sampled regions.

## Which values must be available?

For RMSNorm alone, the finite normalized error of the contrast can also
be recovered from the ten distinct Gram entries of the two candidate
vectors and their two residual vectors. The reduction can start before
the four normalization factors are known. The replay verifies both
error and reference energies against direct finite evaluation on all
6,720 plain-RMSNorm edge cases. The diagnostic SiLU continuation instead
uses the local tangent bound and the nonlinear remainder.

The signed tangent implementation needs two branch error energies and
a baseline energy in addition to the four signed reductions. A staged
version can measure the two radial projections first and then compute
one combined mixed projection. That version needs another visit to the
baseline response or its retention. In a standalone vector format
conversion the input and reconstruction can provide the residual.
For the archived INT8 convolution the exact residual comes from the
FP64 reference computation. No measured schedule for acquiring these
moments from the im2col or Winograd operand paths is used for admission.
There is no device timing, energy, or task quality result in this study.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50121595252)
checks 1,251 finite controls and the 105 paired activation regions.
Its 840 region/route/receiver errors, reference energies and actual
verdicts match the preceding archive. The [index](index.json) binds the
snapshots, complete logs and final report.
