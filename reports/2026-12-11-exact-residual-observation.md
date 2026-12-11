# Direct residual observation survives the explicit arithmetic model

Moving subtraction before the projected matrix product removes the main
roundoff obstacle in the retained Q/X observation path. All473,088 nearest-grid
residual values in the eight saved cohorts are exactly representable in BF16.
At fixed63probes, the two previously promising SANA cases pass all16arithmetic
banks with conservative observation allowances, against0–1 with the old path.
This establishes a useful arithmetic ingredient, not whole-network energy
savings or an implemented acquisition controller.

[Hosted run48837984065](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48837984065)
passed seven tests, exact representability checks of **1,892,352 values**,
strict comparisons of **2,128,896 binary32 output words**, and independent
replay of **725,760 routed admission counts**. Source
`9a84f8d60c65ee6a9ec7398dd6bda2930b35f6c4` is tagged
`snapshot/exact-residual-observation-2026-12-11`.

## The residual can be a legal exact operand

Let X be a BF16 input and Q its unclipped nearest reconstruction on a
power-of-two grid. The current signed INT8 codes times a legal grid step are
BF16-representable. If a reconstructed scalar q is zero, q−x is simply −x.
Otherwise nearest rounding places q and x within a factor of two, so the
classical exact-subtraction condition applies under the declared range and
arithmetic assumptions. Therefore D=Q−X is BF16-exact and its magnitude is
at most half the corresponding quantizer step.

For fixed W8 weights W, define reference Y=XWᵀ and quantization error
E=DWᵀ. A sign bank R and prepared matrix V=RW give two equivalent real
expressions for the projected error: ERᵀ=DVᵀ=QVᵀ−XVᵀ. Their numerical
behavior differs. The first accumulates the small residual directly; the
second subtracts two much larger accumulated results. Both shared-bank
implementations use two HIGH input streams when the reference observation
XVᵀ is included. This is not an additional full receiving GEMM.

The diagnostic uses error-free TwoSum to avoid silently losing a tiny operand
even in FP64. Its independent auditor instead represents BF16 values as exact
integers in units of2⁻¹³³. [Classical error-free transformations](https://doi.org/10.1137/030601818)
are supporting mathematics, not a new inference algorithm or a proposed
unpriced FP64 hardware unit. The nearest-grid argument provides a simpler
runtime condition; overflow, flush-to-zero and custom arithmetic remain
separate contracts.

## Controls and resource ownership

The experiment reuses all eight cohorts,32fixed candidates, the same four
authenticated parameter intervals and the first16old shared banks. It does
not execute a neural network or create a new Monte Carlo risk-validation set.
Static weight bounds retain the two-plane layout and63directions in one
N128panel. BF16 inputs, K128 ordered FP32 accumulation, power-of-two plane
reconstruction and reference rounding follow the previous specified model.
Native accelerator equivalence is not asserted.

Three controls are retained: the old Q/X path with its exact-candidate-partial
allowance, direct observation bounded by measured residual maxima, and direct
observation bounded by the known quantizer half-step. The half-step version
does not require another reduction to discover the residual maximum. Original
reference-observation allowances remain paid; norms/calibrations still use
FP64 diagnostics rather than an outward-certified native acceptance kernel.

Stochastic candidates do not inherit nearest-rounding exactness. None of their
24complete cohorts has an entirely BF16-exact residual. A few ConvNeXt rows
are exact, but the executed whole-cohort policy keeps every inexact cohort on
the old legal Q/X route. No rounded-D product is silently treated as exact,
and no runtime best-of-four candidate selection is claimed.

Every prefix diagnostic owns the **complete prepared63-direction bank**.
Its metadata includes all63directions, so a shorter diagnostic prefix does not
receive free preparation. The primary concrete arithmetic control is fixed63;
the full prefix grid is retained for comparison, not for unbudgeted selection
after seeing current probes. Vector residual formation, metadata and data
movement still require implementation costs.

## Primary admission result

The table uses nearest rounding, tolerance5%, total risk0.002 and equal
error/reference allocation. SANA divides this risk across64row groups in its
original M1024 invocation; only16selected rows are observed. ConvNeXt retains
its sampled-cohort control because its complete invocation size is not
established by these inputs.

| Case | Old Q/X bound | Direct, measured maximum | Direct, known step |
|---|---:|---:|---:|
| ConvNeXt00 | 0/16 | 0/16 | 0/16 |
| ConvNeXt01 | 0/16 | 16/16 | 16/16 |
| SANA02, block0 first step | 0/16 | 16/16 | 16/16 |
| SANA03, block14 first step | 0/16 | 0/16 | 0/16 |
| SANA04, block27 first step | 0/16 | 0/16 | 0/16 |
| SANA05, block0 second step | 1/16 | 16/16 | 16/16 |
| SANA06, block14 second step | 0/16 | 0/16 | 0/16 |
| SANA07, block27 second step | 0/16 | 3/16 | 3/16 |

Measured-maximum and cheap-step controls agree at this primary setting on all
eight cohorts; other settings remain in the capsule. The old primary Q/X
control admits at most one bank even when searching the retained counts and
splits. Its zero-allowance aggregate admission counts, however, match the
ideal aggregates throughout the saved grid. This attributes the failure to
conservative observation conditioning rather than a demonstrated large
rounding error. Equal aggregate counts do not prove identical decisions.

For SANA02 the relative arithmetic error of the projected residual changes
from8.24e−6–9.94e−6 to9.00e−8–1.13e−7. For SANA05 it changes from
8.65e−6–1.16e−5 to9.05e−8–1.20e−7. The denominator here is the true
projected-residual norm, not the reference output norm or final-model error.
The known-step radius is within0.30%–0.56% of that residual observation on
the SANA cases, while retaining the specified reference allowance.

## Admission is not an energy result

With complete-bank preparation paid within the original M1024 invocation,
the SANA issue-price model charges0.805485 on acceptance and1.283746 on
fallback at reference price1. These include two HIGH streams, preparation and
then low output or reference. The low K256 integer mode remains a proposed
hardware action; existing FP8 width alone does not establish that support.
All comparisons retain the same W8 weights.

Buying this observer indiscriminately is not justified: most saved SANA
cohorts still fall back and pay more than the baseline. A cheap acquisition
policy and an actual memory/programming schedule remain necessary. The
ConvNeXt acceptance example makes the distinction explicit: its sampled
issue price is1.992188 even with acceptance, so passing the quality gate is
not sufficient for useful acceleration.

The result does not establish whole-call admission, remaining-row behavior,
actual served-kernel error, outward native decision arithmetic, rare failure
probabilities, final-network quality or hardware energy. It does establish
that the direct exact-residual path preserves useful decisions under the
specified observation-rounding model with a cheap known-step bound.

[Complete evidence](statistics/2026-12-11-exact-residual-observation/README.md)
retains all newly executed direct outputs, every routed control and exact
rational certificates in a1,570,232-byte capsule; parent observations are
referenced rather than copied. Baseline and new outputs are now checked as
uint32words, including signed zeros. Producer/auditor RSS was388,764/411,060
KiB and wall time16.28/20.01seconds, strictly hosted reproduction resources.
Three test-fixture cast warnings from raw NaN bit patterns are preserved in
the exact log; finite-domain tests and numerical replay completed successfully.
