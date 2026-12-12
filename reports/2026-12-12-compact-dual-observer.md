# Compact prepared duals retain fixed-direction correction gains

An actual source-only FP32 observer recovers almost all of the previous ideal
fixed-direction projection with FP32 metadata. BF16 and INT8 metadata retain
smaller gains, with more zero actions. All three formats pass independent
interval and coefficient checks. This closes the missing-observation question
for this bounded experiment; it does not yet validate the receiving backend,
the rounded output correction, final network quality or hardware energy.

## Decision and information available

Let W be the unchanged n-by-k W8 receiver, x the BF16 input and q its unchanged
4/6/8-bit G256 power-of-two rounded representation. Define e=q-x. Prepare the
output direction b=W1, its squared norm t=b dot b, and the dual g=W^T b from W
alone. Preparation uses no activation calibration or reference outputs. The
stored FP32 b must equal the preceding experiment's direction exactly; all
four weight contexts pass this prerequisite.

For the exact coarse product Z=Wq and reference Y=Wx, the useful cross term is
`z=(Z-Y) dot b = e dot g`. An observer can therefore estimate the effect of
one fixed output correction without computing another full matrix product.
It does not thereby observe the entire error norm. The coefficient from the
previous experiment used a reference; the coefficient here is selected from
current e and prepared metadata only, before reference validation is called.

Exactly three formats were fixed before this run: FP32, BF16 converted through
FP32 encoding, and signed INT8 with one power-of-two scale per G256 group.
Each stores a power-of-two upper bound rho on its maximum dual error within
each group, including the valid tail. The observer decodes the dual to FP32,
uses separately rounded FP32 multiplication and a balanced reduction, and
computes an outward radius R. Its metadata term bounds
`sum_groups rho[group] * ||e[group]||_1`; its arithmetic term uses classical
depth-dependent floating-point reduction bounds. Normal-or-zero IEEE FP32
and explicit range checks are prerequisites, not assumptions about an
unspecified accelerator's actual arithmetic.

With `z_hat` the observed cross term and `t_upper >= t`, the actual FP32
decision is zero when `abs(z_hat) <= R`. Otherwise it subtracts R, rounds
the positive margin downward, divides by t_upper with downward rounding,
and restores the sign. Independent exact arithmetic checks the interval and
`c*c*t <= 2*min(c*(z_hat-R), c*(z_hat+R))` for every chosen coefficient c.
This implies `||Z-c*b-Y||² <= ||Z-Y||²` for the ideal product and epilogue.
It is a relative-improvement contract, not an absolute error budget or a
rule selecting activation precision.

## Population and results

All eight preceding full-output groups are retained: 352 source rows and
4/6/8-bit grids, or 1056 row/bit cases per format and 3168 total checks.
Shapes are M128/K768/N192 or M16/K2880/N1152. Exactly the same four pinned
weight intervals, totalling 20,496,384 payload bytes, are retrieved transiently
on the hosted runner. Their raw hashes match the parent. There are no new
models, activations, random draws, calibration passes or basis searches.

Each number is aggregate complete-output SSE divided by the SAME family's
and activation precision's raw RNE SSE. Raw equals one. The oracle column
is the preceding reference-derived exact projection, not a deployable policy.

| Family | Activation bits | Ideal projection oracle | FP32 dual | BF16 dual | INT8 dual |
|---|---:|---:|---:|---:|---:|
| ConvNeXt V2 | 4 | 0.866709 | 0.866709 | 0.867247 | 0.868857 |
| ConvNeXt V2 | 6 | 0.982125 | 0.982125 | 0.982668 | 0.984073 |
| ConvNeXt V2 | 8 | 0.987964 | 0.987964 | 0.988520 | 0.989876 |
| SANA | 4 | 0.984818 | 0.984818 | 0.986028 | 0.989942 |
| SANA | 6 | 0.986692 | 0.986692 | 0.988746 | 0.994333 |
| SANA | 8 | 0.973773 | 0.973773 | 0.975785 | 0.981667 |

FP32 differs from the oracle beyond the table's displayed digits. Compact
formats lose some information through the metadata radius; safe zero actions
are retained in every aggregate. For example, in the first 128-row ConvNeXt
group at eight bits, FP32/BF16/INT8 act on 128/105/87 rows. In the first
16-row SANA group at eight bits, they act on 16/10/6 rows. Every active action
strictly improves ideal SSE; no tested action harms it. The capsule retains
all groups, weak cases, radii, coefficients, ties and primitive counters.

The strong source-fit controls in the
[preceding comparison](2026-12-12-prepared-output-projection.md) still matter:
this direction is not uniformly best in ConvNeXt. Its advantage is a
source-only output-aware coefficient and a checked nonincrease condition,
including the SANA/A4 regime where the preceding source fits harmed output.
Neither the fixed projection nor generic low-rank residual correction is
claimed as a new algorithm.

## Metadata, operations and costs still outstanding

The proposed numeric payload includes stored dual codes, group error headers,
INT8 scale headers when applicable, the FP32 b and eight scalar-constant bytes.
It excludes diagnostic exact integers and NPZ/container overhead. It is not
an implemented engine serialization or a measurement of physical accesses.

| Weight context | N | K | FP32 payload, B | BF16 payload, B | INT8 payload, B |
|---|---:|---:|---:|---:|---:|
| ConvNeXt | 192 | 768 | 3854 | 2318 | 1556 |
| Each of three SANA weights | 1152 | 2880 | 16160 | 10400 | 7544 |

For an active row, the present observer counts 772 multiplications, 2303
additions, five divisions and eight ULP steps at K768; at K2880 these counts
are 2893, 8639, 14 and 17. These include the signed dot, positive magnitude
reduction, group L1 reductions and scalar radius/decision work. Denominators
are prepared constants, but replacing division by prepared reciprocals would
change the arithmetic contract and has not been implemented or validated.
No latency is assigned to these operations.

The implementation consumes K decoded FP32 dual operands and K FP32 residual
operands per row. Stored compact codes, decoded register operands and a
once-per-context metadata load are different costs. Recorded reduction scratch
traffic describes the explicit software trees, not compulsory SRAM traffic
for a possible streaming circuit. Conversely, the counters do not include
residual construction, decoding, every absolute-value/sign/control operation,
metadata header loads, preparation or a physical buffer/port schedule. They
are not a complete hardware cost model. Active correction additionally needs
N output operations and access to b; it is ideal in this phase.

Preparing g is an offline adjoint product, not a hidden runtime observer GEMM.
Its cost and metadata must be amortized over actual weight-context reuse.
The observed complete-output N can span multiple 128-output hardware panels;
the coefficient, context identity and correction must remain coherent across
those panels. Source retention, LHS bandwidth, metadata ports, reduction
readiness and output retirement are unresolved implementation constraints.

## What this establishes and the next discriminating gate

This representation is worth retaining as a strong baseline: a small stored
dual can replace the missing reference cross term, including its rounding
uncertainty. Its modest gains do not justify a full-model campaign or establish
energy savings. The next necessary test changes capability rather than models:
use an explicit finite receiving backend and rounded FP32 epilogue, account
for their error in the decision, and compare the retained improvement with
observation and data-path costs. A fixed-direction correction guarantee still
does not establish the final nonlinear network's quality or a precision
selection algorithm. More general action-specific observation remains a
research question, not an originality claim from this rank-one example.

## Verified execution

[Run 48956587196](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48956587196),
job 150575919124, passed three tests and independent exact replay of all
3168 row/bit/format cases and 1,437,696 rational corrected output entries.
Tested source: `0099f34133f5a65b242a5b3782e654c5737ae35e`. No retry occurred.
The producer and auditor independently reconstruct the same pinned weights;
the auditor imports neither this observer nor its producer and uses a separate
padded-tree replay and exact interval, guard and output-error checks.

[Complete evidence](statistics/2026-12-12-compact-dual-observer/README.md)
contains every result, prepared representation, parent identity and losslessly
reconstructible log. Only the bounded hosted CPU route performs numerical
work. Its duration is not target-chip performance or energy. No engine,
submodule pin or model wrapper changes are part of this experiment.
