# Forward adjacent-pair certificates: optimistic class floor is insufficient

On 1054 of 1056 saved row/bit cases, even the optimistic envelope for the
specified pair/Cauchy observer class cannot improve the strong scalar bound.
The other two cases improve that bound but do not add a single precision
admission at the prespecified local budgets. No case improves the stronger
numerical spectral comparator. Park this particular composition mechanism;
this is not an exclusion of all correlation observers or dynamic quantization.

## Forward domain and unchanged numerics

Reuse eight full-output receivers from ConvNeXt V2 and SANA, comprising 352
selected source rows. Their dimensions are M128/K768/N192 or M16/K2880/N1152.
The source is BF16; the fixed prepared W8 receiver and the containing
power-of-two activation grids remain unchanged. Bits 4, 6 and 8 give 1056
row/bit cases. Valid K tails are retained; M16 is not padded to M128.

This experiment uses the **input-coordinate pair Grams** of those complete
forward receivers. It does not reinterpret the earlier output Grams as forward
geometry. No new weights, neural calls, receiving GEMM, full Gram, eigensolve,
activation capture or random draws are needed: all inputs and pair coefficients
are already present in immutable audited capsules.

## Optimistic observer class and controls

For source residual r=q-x and an adjacent coordinate pair p, the stored exact
2x2 Gram G_p gives `e_p=r_p^T G_p r_p>=0`. The complete receiver error obeys

```text
||sum_p r_p^T W_p||² <= P(r) = (sum_p sqrt(e_p))².
For every positive beta_p,
U_beta = (sum_p beta_p)*(sum_p e_p/beta_p) >= P(r).
inf_beta U_beta = P(r), with zero-energy terms treated by limits.
```

These are classical triangle and Cauchy inequalities. The infimum permits
weights chosen using the current residual and assumes observations are free.
Consequently, failure of P is stronger than failure of one chosen weighting:
retuning beta cannot rescue this fixed pair-composition class. Different
partitions, sparse majorants, nonlinear observations and probabilistic
contracts are outside this conclusion.

The strong scalar bank uses the minimum of the exact Frobenius coefficient
F=||W||_F² and a conditionally enclosed saved Gershgorin coefficient. For
recorded binary64 maximum absolute Gram row sum b, unit u=2^-53 and
`gamma_t=t*u/(1-t*u)`, the latter is

```text
Gamma_up = b/(1-gamma_N) + N*gamma_(2K)*F.
B(r) = min(F,Gamma_up)*||r||².
```

This enclosure assumes a standard IEEE binary64 dot with at most 2K operations
and a nonnegative row sum with at most N operations. The exact W8 lattice and
conservative magnitude bounds check the no-underflow/overflow premises.
The rounding analysis is the classical inner-product model, not a proof for
arbitrary BLAS algorithms or target-chip arithmetic. The saved eigmax is
retained only as a **numerical** stronger comparator; it is not silently
promoted to an outward certificate.

Source residuals and pair energies are exact dyadic rationals. Root brackets
use a common step per row with 64 fractional bits relative to the largest
pair energy. The retained lower/upper bounds bracket P. If the lower bound
is at least B, every U_beta is excluded as an improvement. If the upper bound
is below B, improvement is possible; overlap remains unresolved.

## Results

| Case | Family | Rows excluded, A4 | A6 | A8 | Possible improvements |
|---|---|---:|---:|---:|---:|
| 0 | ConvNeXt V2 | 128 | 128 | 128 | 0 |
| 1 | ConvNeXt V2 | 128 | 128 | 128 | 0 |
| 2 | SANA | 16 | 16 | 15 | 1 at A8 |
| 3 | SANA | 16 | 16 | 16 | 0 |
| 4 | SANA | 16 | 16 | 16 | 0 |
| 5 | SANA | 16 | 16 | 15 | 1 at A8 |
| 6 | SANA | 16 | 16 | 16 | 0 |
| 7 | SANA | 16 | 16 | 16 | 0 |

All cases are classified; no interval remains unresolved. The two possible
improvements do not beat the numerical spectral control. At local relative
budgets 0.5%, 1%, 2% and 5%, both the strong and pair-augmented banks admit
zero rows, even when granted the unpaid true-output norm denominator.
Existing measured RNE errors do meet some budgets, so failed certification
does not imply that the coarse results themselves are all inaccurate.

The reason is structural: pair energy captures cancellation within a pair,
while triangle composition loses cancellation across pairs. For example,
receiver rows (1,0,1,0) and residual (1,0,-1,0) give true error zero but P=4.
A pair Gram with all entries one instead captures residual (1,-1) exactly.
Both examples and all ternary residuals of a small integer receiver are tested.

## Verified execution and retained failure

Successful [run 48947322702](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48947322702),
job150546103983, source `a51ca1c09d4dd0d89b29b6a977051019096811f0`, passed
five tests and independent complete replay of **709632 exact pair-energy/root
checks** and all 1056 row/bit records. The auditor independently decodes source
words, computes literal pair forms, checks integer square brackets, and replays
all classifications and budget readouts without importing producer or core.

First [run 48947062986](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48947062986),
job150545288649, source `3512e5b71f96895472b4221f12573e9b78c5497c`, passed
the initial four tests and completed the producer, but failed the independent
source-byte identity check. The auditor had converted signed zero into a
rational before reconstructing identity bytes, losing the negative-zero sign.
The fix keeps byte identity separate from mathematical values and adds a
signed-zero regression. **All producer numerical report values are identical
between attempts**; only the experiment revision changes. Both complete
capsules and lossless logs are retained, including the first traceback.

[Complete statistics](statistics/2026-12-12-forward-pair-certificate/README.md)
include every row bound, residual/energy-tape identity, class decision, budget
readout and parent/source identity. Reconstructible inputs are referenced,
not duplicated. Hosted CPU durations are not target-chip measurements.

## Research decision

Do not implement this adjacent-pair triangle/Cauchy observer in the engine or
try another weighting after this result. The exclusion concerns its optimistic
information envelope before charging pair products, roots, coefficients,
source retention, gathering and control. Current FP8 geometry does not itself
provide the proposed integer mode. The experiment establishes neither an
energy gain nor full-network quality or a new main PhD contribution.

Further work must change a consequential premise: preserve cross-pair
information, use another valid error contract, or change the computation so
the needed information is a useful by-product. Each alternative needs its own
closest-prior comparison and cost gate; a renamed threshold/model sweep is
not that change.
