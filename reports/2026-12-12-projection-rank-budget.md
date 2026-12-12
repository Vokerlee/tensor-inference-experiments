# Reconstruction information needs a strong error-bound control

On **all 16 retained checkpoint/W8 operator variants**, even a freely chosen
rank-two residual subspace cannot make the corresponding Frobenius error
bound smaller than the prepared numerical spectral bound for the same residual
norm. The optimistic squared-radius multiplier is 2.207–72.162 times the
spectral control. This screens a specific certificate class; it does not
reject source least-squares fitting or every direction-sensitive observer.

[Run 48927019536](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48927019536)
passed five analytical tests and independent complete replay of 16 stored
linear spectra at `b928cf610a1a704f0d0737cd9a32021cf9a1264c`. There were no
failed attempts. The source tag is
`snapshot/projection-rank-budget-2026-12-12`.

## The candidate and the comparison

Fitting the current source x to fixed codes q as a*q+b*1 gives a residual
orthogonal to both 1 and q in exact arithmetic. The already useful product Wq,
prepared W1 and row squared norms then determine each receiver row's energy
outside those directions. A Cauchy bound can use that remaining energy,
without an extra receiving GEMM. Fixed-code scale fitting is already present
in [Idelbayev et al., equation 4](https://patents.google.com/patent/US12762751B2/en);
the affine extension is ordinary least squares. No new quantizer is claimed.

For source residual r with squared norm E and an orthogonal projector P onto
k known directions, the resulting whole-output bound is

    ||Wr||² <= ||W(I-P)||F² E.

The SAME residual also admits the strong prepared control

    ||Wr||² <= lambda_max(W'W) E.

[Fan's maximum principle, Theorem 1 and footnote 3](https://www.pnas.org/doi/pdf/10.1073/pnas.35.11.652)
implies

    ||W(I-P)||F² >= sum_{j>k} lambda_j(W'W),

where eigenvalues are ordered largest first. If this tail is at least the
largest eigenvalue, no rank-k projector can improve the Frobenius certificate
over the spectral control at E>0. Allowing an arbitrary data-dependent
projector is more favorable than restricting it to the constant/code span.
This is an application of a classical inequality, not a new general theorem.

Exact tests also retain a counterexample to source-error reasoning: unit-step
RNE maps x=(1/4,1,2) to q=(0,1,2). Fitting a=7/8 and b=5/24 reduces source
squared error from 1/16 to 1/96, but receiver [0,1,0] changes from zero error
to squared error 1/144. The projected row radius is attained in this example.
The other tests cover all 124 nonzero three-dimensional integer directions
in [-2,2]^3, strict thresholds, the zero operator and constant codes.

## Complete numerical readout

The [parent](statistics/2026-12-11-full-operator-geometry/) contains eight
complete operators and two weight variants each. This is a different static
population from the eight saved activation groups used in the pairing tests.
Only its linear spectra are used; its output-centered spectra do not stand
for source centering. Complete output domains and parent weight identities
remain unchanged. Structural zero source eigenvalues can be omitted from
storage without changing the trace or the nonzero tail.

| Operator | Checkpoint best rank-2 tail / spectral | W8 best rank-2 tail / spectral | Checkpoint / W8 minimum arbitrary rank for a smaller trace bound |
|---|---:|---:|---:|
| ConvNeXt stage 1 fc1 | 36.160 | 36.157 | 166 / 166 |
| ConvNeXt stage 1 fc2 | 33.549 | 33.639 | 160 / 161 |
| ConvNeXt stage 3 fc1 | 72.027 | 72.162 | 671 / 671 |
| SANA block 0 inverted convolution | 11.753 | 11.766 | 404 / 407 |
| SANA block 27 inverted convolution | 19.521 | 19.543 | 848 / 848 |
| SANA block 0 query projection | 2.207 | 2.209 | 26 / 26 |
| SANA block 27 query projection | 30.292 | 30.362 | 628 / 629 |
| SANA block 0 point convolution | 37.987 | 38.051 | 870 / 871 |

The minimum rank is an optimistic threshold for **this trace-bound class**,
not a lower bound on the observations required by every inference method.
It does not price obtaining those directions or imply achievable task gains.
The ratios concern squared-error-bound multipliers, not observed errors.

The producer uses exact Fraction summation on the saved FP64 eigenvalue bits.
The independent auditor does not import the new producer/core: it aligns all
binary denominators to integers, recomputes tails and prefix thresholds, and
checks every summary and parent identity. No spectral tolerance decides the
readout. However, the parent eigenvalues were computed numerically and are
**not outward enclosures**. Exact readout of their stored bits does not turn
them into certified spectra of the actual operators or native hardware.

## Decision, resources and retained evidence

Park the proposed two-direction whole-output Frobenius certificate on these
operators. Any later source fitting must be compared with the same fitting
plus strong spectral control, rather than only with an unfitted quantizer.
A restricted spectral bound, code-cell constraints, selected-output contracts,
nonlinear consumers or calibrated task risk would be different questions.
No additional model or activation sweep is justified by this failed gate.

The producer used 0.36s elapsed / 46,028KiB peak RSS; independent replay used
0.11s / 46,240KiB on the hosted CPU. These are execution-resource records,
not chip time or energy. No weights, source inference, random draws, receiving
products or eigensolver were needed. No numerical work ran locally.

[Complete evidence](statistics/2026-12-12-projection-rank-budget/) retains
all 16 exact readouts, report, independent audit and reconstructible log.
The 4,715-byte capsule has SHA-256
`a80d32347eb8b4019395a24f757cbf6f590624110c1e6a29d703cc84fbd7de7b`.
Report SHA-256:
`de9a641f444982e569088fdbef217e47fc96656a0336604e62e6fe5f8fd86658`.
