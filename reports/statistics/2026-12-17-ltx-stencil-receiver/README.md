# Hardware convolution ordering across spatial receivers

This replay compares implicit im2col and spatial Winograd \(F(2,3)\)
on the same 105 captured LTX-Video regions from 20 `conv1` operators.
The [encoded convolution archive](../2026-12-02-ltx-encoded-convolution-controls)
contains finite INT8 operand paths with FP32 accumulation and output,
learned weights and common FP64 spatial reference. Mode-specific scales
and codes are retained. The native continuation is channel-wise RMSNorm
with epsilon \(10^{-8}\). All continuations in this replay use binary64.
The additional spatial stencils are diagnostic. They apply the same four
coefficients to each channel and each aligned \(2\times2\) patch, before
or after the native RMSNorm. There are eight patches per region.

## Ordering over a family of graph continuations

At each graph cut, organize the reference values in a matrix \(X\) with
one row per patch and channel and four columns for the patch offsets.
Use rows of the same form for the errors \(E_d\), \(E_w\) of direct
im2col and Winograd. Their error Gram matrices are
\(G_j=E_j^{\mathsf T}E_j\), and the reference Gram is
\(G_x=X^{\mathsf T}X\). A stencil with coefficients \(h\) sees a
squared error difference of \(h^{\mathsf T}(G_w-G_d)h\).
If the columns of \(U\) span the allowed stencils, im2col has weakly lower
error for every stencil exactly when \(U^{\mathsf T}(G_w-G_d)U\) is
positive semidefinite. Opposite eigenvalue signs give stencils that prefer
opposite routes. The replay evaluates the extreme eigenvectors by applying
each stencil to the individual tensors and checking the resulting squared
error difference. The sign comparisons use a tolerance of \(10^{-10}\)
times the larger error trace.

| Cut and stencil family | im2col weakly dominates | Winograd weakly dominates | Stencil changes the order |
| --- | ---: | ---: | ---: |
| Convolution output, all coefficients | 13 | 0 | 92 |
| Convolution output, coefficients sum to zero | 13 | 7 | 85 |
| After RMSNorm, all coefficients | 17 | 0 | 88 |
| After RMSNorm, coefficients sum to zero | 17 | 5 | 83 |

Im2col has lower pooled error in all 105 regions before applying a
spatial stencil, at either cut. After RMSNorm, 83 regions allow both
orderings even within the zero-sum subspace. In two of those regions,
im2col was better for each of the three individual zero-sum Haar basis
stencils. A linear combination reverses the order, so testing only basis
responses can miss a reversal.

For a fixed relative error budget \(\tau\), checking all four-coefficient
stencils is equivalent in real arithmetic to checking
\(\tau^2G_x-G_j\) for positive semidefiniteness. After RMSNorm, both
routes pass a 1/32 budget for every stencil in 95 regions and only
Winograd passes in 10. At 1/64, both pass in one, only im2col in five,
only Winograd in six, and neither in 93. This check is retrospective
and uses the reference, so it measures the room for a selector with
information about the consumer. It provides no live admission rule.

A general limitation on marginal statistics follows from the same spatial
form. On a \(p\)-dimensional family, an exact uniform ordering test for all
realizable Gram differences requires \(p(p+1)/2\) scalar observations if
the observations are fixed linear forms of the Gram difference. Otherwise
a nonzero symmetric matrix lies in the sketch kernel. With a suitable sign
and weight it makes a positive definite test matrix fail the order while
leaving every linear observation unchanged. Any symmetric matrix is a
difference of two positive semidefinite matrices, realizable with at least
\(p\) rows. A structured error model or a nonlinear sketch lies outside
this bound.

## Join to the modeled hardware service

The replay joins the same operator geometry to the
[archived banked convolution schedules](../2026-12-17-ltx-banked-lowering-schedule).
The im2col deadline is the earliest spatial completion among examined
im2col schedules at the specified result capacity. Prepared RHS traffic is
minimized among schedules meeting that deadline. Under the aligned split-port
scenario with one tick per K256/N128 issue and four per FP32 vector return,
Winograd meets this deadline in 83 of the 83 post-RMSNorm zero-sum reversals
with a local inverse, preparation pitch one and 2 MiB of result storage.
This drops to 29 with 16 KiB, 19 at preparation pitch four and 2 MiB, or 48
with the external inverse at pitch one and 2 MiB. The deadline covers the
completed spatial convolution output. It does not time the stencils.

For operator 42, region 1, the pooled relative errors after RMSNorm
are 1.209% and 1.453% for im2col and Winograd. Two zero-sum stencils
selected as eigenvector witnesses give 4.903% versus 2.144% and
1.737% versus 2.592%, respectively. At a 2.5% budget the admissible
route changes. In the 2 MiB local-inverse scenario the modeled spatial
completion ticks are 667 and 659. Winograd saves 192 matrix issues and
49,152 B of LHS issue payload, with 599,040 additional RHS bytes and
192 additional inverse vector additions. These are scenario-dependent
service and traffic counts. Device energy and generated-video quality
are unmeasured.

## Reproduction

The [successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50071223814)
recomputes the 210 graph-cut comparisons and checks the RMSNorm energies
against the archived replay. The first run stopped at a misplaced manifest
key before numerical evaluation. The [index](index.json) binds the source
revision, 33 source and input files and both logs. No new model execution
is needed. From the repository root, use the pinned NumPy dependency and run
`OPENBLAS_NUM_THREADS=1 python scripts/ltx_stencil_receiver_gram.py --output /tmp/ltx-stencil-receiver`.
