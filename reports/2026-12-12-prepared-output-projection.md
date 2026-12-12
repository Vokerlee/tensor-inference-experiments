# A fixed receiving-output direction has modest ideal correction headroom

Choosing a correction coefficient in receiving-output geometry avoids the
source-fit harms of the previous experiment. With the fixed direction W1,
ideal aggregate squared-error ratios versus raw RNE range from0.866709 to
0.987964 across the six family/precision combinations below. These are exact
output-error diagnostics with unpaid preparation and a reference-derived
cross term, not hardware energy savings or a new low-rank algorithm.

## Question and strong controls

The previous source-fit correction reduced source error yet harmed receiving
error in some regimes. Here the representation, precision and direction stay
fixed; only the coefficient respects the receiving metric. Let W be the fixed
n-by-k matrix, x its source, q the unchanged rounded source, Y=Wx and Z=Wq.
The direction b=W1 uses the k-vector of ones. For d=Z-Y,

```text
c = (d dot b)/(b dot b),  if b is nonzero; otherwise c=0.
Eprojected = ||d-c*b||² = ||d||²-(d dot b)²/||b||².
```

This is classical orthogonal projection. It minimizes squared output error
along this fixed direction in exact arithmetic and never increases raw error.
Raw/current-key/affine/source-best-key1 controls from the parent are retained.
The experiment does not search for a new basis, tune thresholds or use a new
model. Prepared principal-direction and mean-bypass experiments already exist;
this control does not supersede them or reproduce their deployment costs.

The coefficient above uses an **offline reference**. A possible runtime
equivalent for exact Wq is `c = (e dot g)/||b||²`, where e=q-x and the dual
g=W^T b is prepared once. This gate does not construct g or validate its
stored precision, source reduction, arithmetic, ports or timing. An ordinary
cached b does not supply g for free. Computing a fresh arbitrary dual would
be a separate receiving adjoint product, not an acceptable hidden observer.

## Population and exact scope

Use only the parent's saved integer products for eight full-output groups,
352rows and4/6/8-bit fixed G256 POT grids:1056row/bit cases. BF16 source,
fixed W8 receiver, K tails and complete N are unchanged. Dimensions are
M128/K768/N192 or M16/K2880/N1152. No new parameters, receiving products,
Grams, eigensolves, draws, captures or neural calls are required.

The producer computes the rational closed form using integer common units.
The independent auditor imports neither producer nor core: it reconstructs
every corrected output component as a rational, sums literal squares, checks
orthogonality to b, every reference norm, coefficient, comparison and budget
count. It independently encodes aggregate fractions. Exact products and units
remain in the immutable parent capsule instead of being copied.

## Results

Smaller ratios mean less aggregate complete-output SSE. Each ratio below is
relative to the SAME family/precision raw RNE, not relative to the affine fit.

| Family | Bits | Raw | Current key | Affine source fit | Best source key1 | Fixed output projection |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt V2 |4|1|1.004044|0.889772|0.852122|0.866709|
| ConvNeXt V2 |6|1|0.981394|0.975829|0.961433|0.982125|
| ConvNeXt V2 |8|1|0.997301|0.996202|0.986735|0.987964|
| SANA |4|1|1.124274|1.123719|1.082663|0.984818|
| SANA |6|1|1.006925|1.006970|0.998125|0.986692|
| SANA |8|1|0.999657|0.997913|0.996475|0.973773|

The fixed direction is useful relative to raw in all six aggregates. It is
not uniformly strongest: existing source controls remain better in some
ConvNeXt regimes, while the output projection avoids their SANA/A4 failure.
The source-best-key selector is still unpaid exhaustive search with captured-
order availability assumptions. This comparison therefore demonstrates
different information content, not a deployment ranking at equal cost.

Rowwise nonincrease versus raw follows from the mathematical projection and
is independently checked. It does not imply nonincrease versus every parent
control, after finite arithmetic, or after a nonlinear network suffix.
All row comparisons, weak cases and fixed0.5/1/2/5% budget counts are retained.
No budget is selected afterward to make an adaptive policy appear successful.

## Decision and unresolved costs

This is enough to retain a receiver-aware correction as a modest strong
baseline and to examine the cost of its actual information. It is insufficient
to select a main PhD algorithm or launch a full network campaign. Existing
rank-aware and residual-aware methods remain comparisons; no novelty follows
from replacing calibration by an arbitrary fixed direction.

The next meaningful question is whether a small stored dual and cheap finite
source observation preserve useful gains after paying their errors and costs.
Preparation, K-dimensional dual reads, source retention, weighted reductions,
N-dimensional correction, metadata precision and complete-output retirement
all count. A full reference output cannot be used by a runtime selector.
An ideal rational correction does not certify a componentwise-rounded FP32
epilogue, and local error improvement does not certify network quality.

## Verified execution

[Run48954508849](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48954508849)
passed three tests and independent replay of1056row/bit cases and479232exact
rational corrected entries at source `b12834bc8427292197537a9cd9e23a412d2087ac`.
No retry was needed. [Complete evidence](statistics/2026-12-12-prepared-output-projection/README.md)
includes every record, source/parent identity, audit and reconstructible log.
All numeric work used the bounded hosted CPU route. Its duration is not
target-chip performance or energy; no engine or network wrapper is changed.
