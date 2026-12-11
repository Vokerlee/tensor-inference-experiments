# Finite paired observations: exact coefficients do not remove every allowance

Follow-up: [direct exact residual observation](2026-12-11-exact-residual-observation.md)
compares a better-conditioned path and adds strict uint32 checks of the
retained baseline outputs. The original source and evidence below remain
unchanged.

An explicit BF16-input/FP32-accumulation model verifies exact prepared
coefficients and candidate partial sums on all eight saved cohorts. A
weight-only range bound also reduces SANA coefficient storage from three to
two signed-byte planes, allowing up to 63 probes in the same N128 output
panel. However, at the predeclared count42, conservative observation allowances
reject the nearest-even cases that pass the ideal comparison. This distinguishes
arithmetic-path conditioning from the earlier ideal-probe opportunity.

[Hosted run 48833775299](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48833775299)
passed four tests, independent replay of **30,191,616 exact candidate partials**,
**1,774,080 native-model output values**, **725,760 admission counts** and
**192 explicit integer coefficient witnesses**. Immutable source
`e4af06ad4f93c1712af42e2779e7aa23a4adc0ac` is tagged
`snapshot/paired-probe-native-2026-12-11`. This is a specified arithmetic model,
not verified equivalence to a physical accelerator.

## The same data and declared trials

The experiment reuses the eight source cohorts, 32 candidate outputs and
reference rows of the [actual paired sampling](2026-12-11-paired-probe-sampling.md).
Only the same four parameter intervals are fetched on the hosted runner,
totaling 20,496,384 bytes. No neural model is executed and no local numerical
job or parameter download occurs.

Each case uses the first16 previously declared shared banks with seed
`1712000 + 100*index`. Random generation retains the original stream width127
before taking a prefix. These are arithmetic controls, **not a new experiment
validating rare failure probabilities**. Trials are vectorized independently;
the 16 banks are not simultaneously placed on one physical array. Each bank
has at most126 encoded output slots and uses its own legal plan.

All legal prefix counts through63 are retained for these controls, together
with both risk scopes, three total risks, five allocations, four relative-error
budgets and three allowance variants. Parent X/Y/Z identities are preserved.
The saved SANA rows remain a sample of16 from an original M1024 invocation;
no unsampled-row or whole-model quality is inferred.

## A tighter layout is fixed before sampling

For reduction group g the existing W8 matrix has a shared power-of-two step
a_g and integer codes c[n,k] in [-127,127]. A projected integer coefficient is
t[i,k]=sum_n R[i,n]c[n,k], where R contains independent signs. Its absolute
value is bounded by the column sum B[k]=sum_n |c[n,k]|. This fixed-weight
bound can be much smaller than the earlier universal127N bound.

| Complete weight matrix | Maximum B[k] | Previous planes | Weight-bounded planes |
|---|---:|---:|---:|
| ConvNeXt fc2 | 2445 | 2 | 2 |
| SANA block0 final projection | 11647 | 3 | 2 |
| SANA block14 final projection | 24046 | 3 | 2 |
| SANA block27 final projection | 22830 | 3 | 2 |

All four bounds fit two balanced base256 digits with full signed-byte range
[-128,127]. The symmetric range [-127,127] would leave missing residues;
the -128 boundary is explicitly tested. Two planes permit63 probes rather
than42. The layout depends on fixed W before R, not on favorable current
probe outcomes, so it does not introduce count selection after observing a
current bank. A wider BF16-exact signed-integer alphabet is recorded as a
separate metadata control, not used by the executed primary codec.

Computing column bounds, retaining metadata and invalidating it when weights
change are real preparation work. This diagnostic does not establish their
energy cost. Every comparison uses the same fixed W8 matrix; it does not claim
an activation benefit by silently changing original model weights.

## Executed finite-arithmetic path

The model uses legal BF16 source/candidate values and BF16-exact digit weights.
Products are exact under the checked range conditions. Each K128 panel is
accumulated through ordered FP32 additions. The plane power-of-two scale is
then applied, and digit planes and reduction panels are accumulated in a
declared FP32 order. Finally the candidate and reference observations are
subtracted in FP32. The producer uses FP32 operations; the independent auditor
reverses matrix orientation and explicitly rounds each FP64 sum back to FP32.
Every saved output value agrees exactly. The comparison checks floating-point
values; it does not distinguish positive and negative zero bit patterns.

Preparation on a common W8 power-of-two grid can be exact: every partial
integer sign sum remains below2^24, and checked scaling stays in range.
Actual scaled FP32 preparation agrees with the independent integer-valued
oracle; explicit Python-integer witnesses check selected complete dot products.
These facts do not assert that another weight-scale layout or hardware
arithmetic has the same behavior.

Each candidate is a reconstructed integer code times one power-of-two step
per row/K256 group. A signed-byte digit product has magnitude at most127*128;
even a K256 sum fits exactly within FP32's integer precision. The actual
K128 candidate partials are tested exactly across every bank, plane and mode.
This does not make the original-input observation, plane/group reconstruction
or final subtraction exact. Normal/range violations are rejected rather than
silently assigned zero error.

## Conservative allowances without another receiving product

The allowance uses only input/candidate maxima per K256 group, prepared
coefficient-digit magnitude metadata, and observed candidate/reference maxima.
No additional absolute-value receiving GEMM supplies it. With P=ceil(K/128)
and D digit planes, generic accumulation uses rounding depth128+PD. Exact
candidate partials reduce its own depth to PD, while the reference retains
the generic depth. A separate term covers the final subtraction.

All positive sums, gamma factors and squared row allowances are computed as
exact rational numbers in the diagnostic. Frobenius radii are rounded to the
conservative side and independently checked against the exact squared bound.
Fractions are a verification instrument, not a proposed runtime implementation.
Runtime metadata, reductions and outward arithmetic still require a design.

Three controls are retained: zero allowance, generic allowance for both
products, and exact-candidate-partial allowance. The gate adds the error
observation radius to its numerator and subtracts the reference radius from
the witness. Norms and calibration decisions remain FP64 diagnostics, so
the experiment is **not an outward-certified native acceptance kernel**.

## What survives and what does not

At count42, total risk0.002, equal allocation, whole-invocation budget and
relative tolerance5%, nearest-even admissions among the16 arithmetic banks are:

| SANA case | Ideal | FP32, zero allowance | Generic bound | Exact candidate partials |
|---|---:|---:|---:|---:|
| block0, first step (02) | 3 | 3 | 0 | 0 |
| block14, first step (03) | 0 | 0 | 0 | 0 |
| block27, first step (04) | 0 | 0 | 0 | 0 |
| block0, second step (05) | 12 | 12 | 0 | 0 |
| block14, second step (06) | 0 | 0 | 0 | 0 |
| block27, second step (07) | 0 | 0 | 0 | 0 |

The aggregate admission counts of the zero-allowance model coincide with the
ideal ones at this setting. That does not validate dropping allowances or
establish that every individual decision or all63 counts agree. The rigorous
projection envelopes consume the demonstrated count42 opportunity; their
rejection is not proof that the actual arithmetic error is large. All other
counts and controls remain in the capsule rather than being silently
generalized from this table.

Independently, the tighter layout permits repricing the **already measured
1024-bank ideal-probe decisions**, with their existing simultaneous envelope.
For nearest-even SANA and paid invocation-owned preparation, the sampled-cohort
selective proxy is0.888257/0.890429/0.913516 under a cohort risk contract and
0.928488/0.929621/0.945012 under the whole-call allocation. Values are lower,
point and upper costs normalized to the reference issue demand. They still
use an offline acquisition/count oracle. This larger ideal opportunity is not
a result for the allowance-bearing finite gate or for unmeasured full calls.
ConvNeXt remains at the selective baseline1.

## Interpretation and retained evidence

The remaining problem is not solved by assuming ideal arithmetic or only
choosing a better probe count. The algebraically equivalent observation paths
can have different finite-arithmetic allowances. A useful next comparison must
change the observation implementation under explicit representability/range
conditions, keep the old path as a control, and test the full saved count grid.
Preparation, data-path costs and acquisition remain separate obligations.

[Complete evidence](statistics/2026-12-11-paired-probe-native/README.md) retains
all native-model reference/error projections, rational certificates, radii,
all admissions, layout metadata, repriced old controls and the independent
audit in a6,741,022-byte capsule. Its raw job log is byte-exact reconstructible.
Producer/auditor RSS was391,088/398,056 KiB and wall time16.26/18.52 seconds;
these are hosted reproduction resources, never target hardware time or energy.
