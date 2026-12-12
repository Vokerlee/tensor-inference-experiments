# Fixed-direction correction retains modest gains with a finite FP32 epilogue

The compact-dual baseline retains a local error improvement after an explicit
FP32 multiply/subtract epilogue and conservative backend/epilogue guards.
Every served correction passes independent exact checks. The experiment uses
saved A8 outputs rather than another receiving product. It establishes a
bounded numerical baseline, not a new low-rank algorithm, a precision selector,
final network quality or hardware energy savings.

## Arithmetic and the information used

Keep the same fixed W8 matrix W, BF16 source x, A8 candidate q, direction
b=W1 and prepared dual g=W^T b. Let Y=Wx be the exact mathematical reference,
Z the **actually emitted** candidate and xi=Z-Wq its backend defect. For
h=Z-Y and e=q-x, the correction-relevant scalar is

```text
z = b dot h = e dot g + b dot xi.
```

The runtime interface accepts current e/q, prepared metadata and Z. It never
accepts Y, Wq, a reference error or an additional full receiving/adjoint GEMM.
References appear only afterward in independent validation and readouts.
The candidate precision stays A8 throughout; correction at a fixed precision
is not an adaptive precision-selection policy.

The saved LOW backend computes signed A8/W8 K256 tiles exactly in INT32,
reconstructs their power-of-two scales exactly in the checked FP32 range,
and merges tiles in order in FP32. This is a declared arithmetic model and
proposed integer mode; support for FP8 does not establish support for INT8.
Complete N is retained, including multiple 128-output hardware panels.

There is an important population limitation: the preceding independent audit
records **zero LOW backend error in all eight groups**. The saved emitted
outputs are still used and their identities checked. This run validates the
outward allowances and the finite epilogue on those outputs, but does not
supply a neural example with nonzero xi. In particular, the conservative
backend allowance must not be described as a measured backend error.

## Sufficient condition with inexpensive group metadata

For each valid G256 group I_j, prepare outward FP32 constants

```text
beta_j  >= max over k in I_j of sum_i |W_ik|,
alpha_j >= max over k in I_j of sum_i |b_i W_ik|.
```

With J groups, FP32 unit roundoff u=2^-24 and gamma_J=J*u/(1-J*u), current
upward L1 sums E_j=||e[I_j]||1 and Q_j=||q[I_j]||1 supply

```text
eta1 = gamma_J * sum_j beta_j Q_j,     bounding ||xi||1,
etab = gamma_J * sum_j alpha_j Q_j,    bounding |b dot xi|,
H1   = sum_j beta_j E_j + eta1,        bounding ||h||1.
```

This follows from the componentwise ordered-merge rounding bound and the
triangle inequality. The compact-dual source radius is enlarged by etab.
Call the resulting interval [L,U]. A signed coefficient c uses the endpoint
nearest zero, a stored upper norm tUpper>=b dot b, and downward rounding.
An interval containing zero yields a zero action.

The finite update uses **two separately rounded operations**, not an FMA:
`p=fl(c*b)` and `served=fl(Z-p)`. Prepared upper B1>=||b||1 and
BInf>=||b||inf, plus a paid output maximum ZInf>=||Z||inf, give

```text
etaInf >= u*ZInf + (2*u+u*u)*|c|*BInf.
```

For normal-or-zero arithmetic with no nonzero product underflow, etaInf bounds
the maximum epilogue defect relative to Z-c*b. Expanding the squared-error
change and applying the L1/L-infinity Holder inequality gives the sufficient
test

```text
c*c*tUpper + 2*etaInf*(H1 + |c|*B1) + N*etaInf*etaInf
    <= 2*min(c*L, c*U).
```

The implementation evaluates the left side upward and a lower right side
through explicit FP32 operations. A failed test returns Z bit-for-bit without
applying a zero epilogue. Every bound, interval, coefficient, output word,
work counter and exact reference SSE is independently replayed. Classical
floating-point/projection bounds are supporting mathematics, not an asserted
new theorem or device-equivalence proof.

## Complete saved population and results

All eight preceding full-output groups are retained: 352 rows and three
prespecified FP32/BF16/INT8 dual formats, giving 1056 row/format cases.
The same four bounded weight intervals prepare alpha/beta on the hosted
runner; no new model, source capture, receiving product, basis search,
calibration pass or randomness is used. **Only A8 has saved emitted outputs
here; no finite 4/6-bit result is inferred.**

Each entry is aggregate complete-output SSE divided by the SAME family's raw
emitted A8 SSE, relative to the same exact Y. Smaller means less error.

| Family | Dual format | Raw | Finite phase1 coefficient, unguarded | Backend allowance only | Full finite guard |
|---|---|---:|---:|---:|---:|
| ConvNeXt V2 | FP32 | 1 | 0.987964 | 0.987964 | 0.988021 |
| ConvNeXt V2 | BF16 | 1 | 0.988520 | 0.988524 | 0.988683 |
| ConvNeXt V2 | INT8 | 1 | 0.989876 | 0.989882 | 0.990200 |
| SANA | FP32 | 1 | 0.973773 | 0.973774 | 0.973899 |
| SANA | BF16 | 1 | 0.975785 | 0.975828 | 0.976977 |
| SANA | INT8 | 1 | 0.981667 | 0.981731 | 0.982909 |

All served corrections strictly improve SSE; rejected or zero actions tie.
For example, the first ConvNeXt group's FP32/BF16/INT8 modes serve 111/89/69
of 128 rows; the first SANA group serves 6/2/2 of 16. The output guard rejects
additional proposed corrections even when the source/backend interval has a
sign. Every rejected row stays in the aggregate.

The two unguarded controls also have no observed harms in this population.
That observation does not establish their universal safety. The exact
native-output projection oracle retained in the capsule optimizes the ideal
line Z-c*b. Componentwise rounding can move off that line and occasionally
beat its SSE in later digits; it is not a lower bound for all finite outputs.

## Work, costs and decision

New proposed numeric metadata add 36 bytes for K768 and 108 bytes for K2880:
two FP32 group arrays and three scalar bounds. The already stored norm upper
is reused; its copied diagnostic NPZ field is not another deployment header.
Compact-dual codes, b and existing descriptors remain additional base state.

For the first served FP32 row at K768/N192, the implementation reports
795 scalar multiplications, 3848 additions, 12 divisions, 54 ULP steps and
194 comparisons, plus 192 epilogue multiplications and 192 subtractions.
At K2880/N1152 the corresponding first-row pre-epilogue counts are
2943/14417/39/135/1154, plus 1152 multiplications/subtractions if served.
Rows rejected earlier have different costs. Complete per-row and per-mode
counters remain in the capsule rather than being replaced by one average.

This intentionally unfused implementation repeats group E sums and computes
the preceding observer's unused initial coefficient; both are charged.
Static-denominator reciprocal replacements, shared reductions and streaming
circuits are not implemented or assumed free. Scratch counters describe the
software trees, not compulsory hardware SRAM traffic. Residual formation,
decoding, all sign/absolute-value/range/control operations, preparation,
physical ports and buffering remain outside these partial counters.

The coefficient spans all N panels, and its epilogue guard waits for an output
maximum. Source retention, metadata reuse, output buffering and retirement
therefore matter. A K-dimensional observation is cheaper in operation count
than a complete N-by-K GEMM, but throughput, overlap and energy do not follow
from that comparison. CPU/CUDA duration is not target-chip performance.

Retain this method as a finite, reference-free baseline with a declared local
contract. Its modest same-precision improvement does not justify a full-model
campaign or a claimed energy optimization. Further work should broaden the
scientific question about which paid information is sufficient for useful
numerical actions, rather than keep tuning this fixed direction or add models
to make a classical correction appear novel. Final consumers, precision
choice and hardware costs remain separate requirements.

## Execution and preserved attempts

[Run 48958969214](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48958969214),
job 150583477684, passed three tests and independent replay of all 1056 cases
and 479,232 corrected output words at source
`4348cc0fcead3365fbbca0c4dd3911de886878a4`.
The auditor imports neither this producer nor its correction core. It
reconstructs prepared bounds separately, replays scalar decisions and output
operations independently, and decodes FP32 words to exact integers for SSE
and backend/epilogue checks.

The first run failed test collection because the source import path was
missing. The second stopped in tests at an undefined infinity name. The third
passed tests but stopped before any case at candidate word identity: direct
rounding kept negative zero while the saved integer backend reconstructed
positive zero. The final producer reconstructs integer codes exactly as that
backend, and its unchanged strict identity check passes. Each fix is atomic;
all four logs and the third run's partial capsule are retained in the
[complete evidence](statistics/2026-12-12-finite-dual-correction/README.md).
