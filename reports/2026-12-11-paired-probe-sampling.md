# Paired observations: actual admission and invocation-owned preparation

Actual residual observations admit useful low-precision candidates on two of
the six saved SANA cohorts even after charging preparation to the original
matrix invocation and allocating its risk across row groups. This is a
fixed-capture opportunity with an offline acquisition oracle, not measured
whole-network energy or a deployed controller. The independent-bank variant
does not improve the primary whole-call-budget selective proxy.

[Hosted run 48828398866](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48828398866)
passed five tests, independent replay of **975,360 admission counts**,
**6,242,304 projection-energy values** and **15,240 calibration values**.
Immutable source `00511fc53a995e52b53fad597843a4a8e072a2e3` is tagged
`snapshot/paired-probe-sampling-2026-12-11`.

## The original call is larger than the saved sample

The original SANA report and its unchanged capture producer establish a
`[1, 2880, 32, 32]` input and `[1, 1152, 32, 32]` output for the final
pointwise FFN projection. Flattening spatial positions gives **M=1024**,
K=2880, N=1152. Only 16 evenly spaced rows were captured. The
[previous payback screen](2026-12-11-paired-probe-payback.md) correctly priced
preparation per 16-row cohort, but this is not the only causal ownership scope.
The [verbatim source report](statistics/2026-12-11-paired-invocation-scope/README.md)
retains the evidence without copying model or activation arrays.

One fresh bank may potentially serve all 64 groups of 16 rows within this
single invocation. All input rows and candidate values must be fixed
independently of the bank; accept/fallback decisions must not change another
group's inputs or candidate. This does not assume reuse across diffusion steps.
Preparation on the same array is then charged as s/1024, rather than s/16,
where s is the number of projected output directions. Live storage still uses
one group; the full matrix need not fit the argument memory simultaneously.

The saved group does not establish admission or accuracy on the other groups.
Reported costs apply to measured cohorts with this potential invocation-owned
preparation charge. They must not be extrapolated into measured full-call gains.

## Two risk contracts and two bank couplings

For fixed input X, fixed W8 weight matrix W and candidate Q, define the
reference Y=XWᵀ, candidate output Z=QWᵀ and residual E=Z−Y. A sign bank R
produces error energy T_E=||ERᵀ||F² and reference energy T_Y=||YRᵀ||F².
The tested exact-real gate is

`T_Y > 0`, `ell > 0`, and `T_E * c <= epsilon² * T_Y * ell`.

Here epsilon is the relative Frobenius error budget, ell the lower-tail
calibration for error energy, and c the upper-tail calibration for reference
energy. Their two failure budgets sum to the declared total risk. The
previously derived sign-moment and optimized upper-MGF calibrations are used;
no stochastic-rounding certificate is required for a nearest-even candidate.
Zero/zero observations are rejected.

The sampled-cohort contract spends the declared risk on one group. The
whole-invocation allocation divides it by 64 for SANA. A union bound over
predetermined groups remains valid with one shared bank; it does not require
independent group failures. If every accepted group meets the same relative
Frobenius budget and rejection returns its reference, summing squared group
errors gives that budget for the complete matrix. This is a conditional
mathematical contract, not an observation of all rows or a final-network bound.
ConvNeXt's full invocation size is not established by this scope input, so its
second risk-scope control duplicates the cohort calibration and is explicitly
marked unavailable as a whole-call claim.

At s=42, total risk 0.002 and equal error/reference allocation, the cohort
constants are ell=11.405455 and c=85.835615. Allocating the same total risk
over 64 groups gives ell=5.129343 and c=100.976399: legitimate preparation
amortization is accompanied by a stricter statistical requirement.

The shared variant pairs ER₀ᵀ with YR₀ᵀ. The independent variant pairs ER₀ᵀ
with YR₁ᵀ. Each case uses fresh PCG64 namespaces `1712000 + 100*index` and
`2712000 + 100*index`. Four fixed candidates share R₀ for a controlled
comparison; this is not adaptive runtime candidate selection. PCG64 trials
are reproducible numerical diagnostics, not a native random-generator proof.

## Data and retained statistics

The experiment reuses eight saved source cohorts and all 32 existing candidate
outputs: nearest-even plus three finite-P256 stochastic-rounding draws per
case. Only missing reference Y rows are reconstructed from the same four
authenticated parameter intervals, totaling 20,496,384 bytes on the hosted
runner. Reference norms and all candidate-error norms match the prior capsule;
the producer also checks an old nearest-even projection prefix. No model is
executed and no local numerical job or parameter download occurs.

There are 1024 banks per case, batches of 16, and all counts 1 through 127.
All three total risks, five allocations and four error budgets are retained.
The simultaneous 99% Hoeffding envelope covers 975,360 admission comparisons,
including both bank couplings and risk scopes. It concerns conditional bank
trials on fixed captures, not network-input variability. Rare failure counts
do not validate a tiny native failure probability.

The capsule stores raw joint energies at counts 1, 8, 16, 24, 32, 42, 63, 96
and 127, reference matrices, all-count means/variances/covariances, every
admission count, separate error-upper/reference-lower failures, cost minima,
their selected counts and packed primary decisions. Parent candidates and
seeds reconstruct unsaved prefixes; large duplicate raw grids are avoided.

## Independent observations cost more than a second seed

The legal-input variant computes QV₀ᵀ and XV₀ᵀ, then subtracts the output
vectors, where V₀=R₀W. This avoids silently rounding the residual input Q−X
to BF16. An independent reference additionally needs XV₁ᵀ. Both X products
can share one HIGH pass only while their encoded output slots fit N128.
Otherwise the independent variant needs **three HIGH input streams**, against
two for a shared bank. All such issue demands and both bank preparations are
charged. Native product/subtraction/scale allowances remain unvalidated and
are optimistically zero in this diagnostic.

At N1152 and s42, three signed-byte planes use 126 output slots per bank.
The shared bank occupies 725,760 BF16 bytes; independent banks occupy
1,451,520 bytes. The explicit schedule retains banks while staging a BF16
view of one original W8 weight panel. Its low-phase argument footprints are
1,601,280 and 2,327,040 bytes respectively. The second exceeds the **shared**
2 MiB argument capacity; that plan is excluded without discarding its raw
statistical observations. Smaller independent plans remain in the comparison.
Compact INT8 weight staging is a separate possible schedule, not silently
credited here. Capacity fit does not prove sufficient ports or throughput.

Costs are normalized equal-price array issue demands, including preparation,
two or three observer streams, then low-precision output or reference fallback.
The proposed integer K256 mode is not assumed to be already supported merely
because FP8 has that width. Weight loading, programming, conversion, fill/drain,
physical memory energy and an implementable acquisition rule remain separate
obligations. Original model weights are not silently changed to claim an
activation-quantization benefit: every candidate and reference uses the same W8.

## Primary result: epsilon 5%, total risk 0.002, reference price 1

For the nearest-even candidate, shared-bank count-42 admissions are:

| SANA case | Cohort risk | Whole-invocation allocation |
|---|---:|---:|
| block 0, first step (02) | 1024/1024 | 607/1024 |
| block 14, first step (03) | 0/1024 | 0/1024 |
| block 27, first step (04) | 0/1024 | 0/1024 |
| block 0, second step (05) | 1024/1024 | 855/1024 |
| block 14, second step (06) | 0/1024 | 0/1024 |
| block 27, second step (07) | 572/1024 | 0/1024 |

The statistical and cost grids retain unfavorable candidates and all other
settings. Fresh preparation for every 16-row cohort has no primary selective
gain. The six-cohort SANA diagnostic with offline selective acquisition gives:

| Candidate / bank / risk contract | Conditional cost lower, point, upper |
|---|---|
| Nearest-even, shared, cohort | 0.907303, 0.915968, 0.939055 |
| Nearest-even, shared, whole-call allocation | 0.934019, 0.945607, 0.960998 |
| Nearest-even, independent, whole-call allocation | 1, 1, 1 |
| Stochastic 0, shared, cohort | 0.926535, 0.928467, 0.943858 |
| Stochastic 1, shared, cohort | 0.927186, 0.932423, 0.947814 |
| Stochastic 2, shared, cohort | 0.926861, 0.928849, 0.944240 |
| All three stochastic candidates, shared, whole-call allocation | 1, 1, 1 |

These values charge preparation within the original M1024 invocation. The
family uses an offline per-case count/acquisition oracle and optimizes a common
risk split separately for each cost endpoint; the endpoints need not select
the same policy. Remaining rows have not been measured. Therefore the table
is neither a measured whole-call gain nor a result for a deployed selector.

For cases02/05 alone, shared-bank whole-call-budget optimized cost intervals
are 0.819137–0.911483 and 0.784977–0.854503. The other four measured cohorts
do not justify purchasing this observer under the primary contract. This
isolates the acquisition problem rather than hiding it in an average. Higher
reference prices and all alternative risks remain in the capsule. ConvNeXt
does not benefit under this observer schedule, even with ideal preparation.

## What this establishes and what remains

Direct residual observations remove enough conservatism to reveal a paid
opportunity on existing captures. The ownership scope of preparation matters,
but its larger risk contract can consume part of that opportunity. Independent
observations can have similar admission yet lose after extra streams and
memory are paid. These are concrete distinctions for a runtime design, not
a novelty claim about randomized residual checking.

A usable method still needs a cheap acquisition policy and a validated native
coefficient/arithmetic path; further Monte Carlo tuning alone does not resolve
them. Current positive figures also require testing remaining rows and final
network quality before a broader performance claim. Prior random matrix
verification already covers residual testing; paid early precision selection
and its exact information/risk/cost contract must be compared separately.

[Complete evidence](statistics/2026-12-11-paired-probe-sampling/README.md) retains
the 4,730,196-byte capsule and exact reconstructible log. Producer/auditor RSS
was 257,944/253,176 KiB and wall time 14.92/16.34 seconds, strictly hosted
reproduction resources. The initial failed test expected two oversized bank
staging plans to fit; its source tag and exact log are retained. The corrected
test asserts the actual boundary, leaving the cost mask unchanged.
