# Common Winograd planes at a nonlinear vector receiver

The [paired LTX comparison](../2026-12-17-ltx-lowering-receiver-comparison)
found that the horizontal difference changes the numerical ranking
of hardware implicit im2col and spatial Winograd. This experiment
asks whether a composed ReLU and horizontal difference can also
remove Winograd matrix work. It uses the same archived learned
convolutions, fixed INT8-encoded execution, FP32 Winograd plane
products, native FP32 biases, and common FP64 spatial reference.
No new convolution products or checkpoint materialization are
needed. Bias and inverse reconstruction are reconciled with the
archived output under an explicit rounding allowance.

## What can be skipped

For each adjacent horizontal pair in a Winograd F(2,3) tile,
four planes contribute the same shift to both spatial results.
These planes have horizontal transform index 1. A linear
difference cancels their contribution in exact arithmetic. After
ReLU, write the output as
\[
    f(c)=\max(0,b+c)-\max(0,a+c)
\]
with known contributions \(a,b\), including bias, and a shared
shift \(c\). If \(b\ge a\), this is \(c+b\) clipped to
\([0,b-a]\). If \(a>b\), interchange the arms and negate the
result. Therefore an interval \([L,U]\) for the remaining shift
gives an exact interval-wise worst omission error at its two
endpoints. This uses the shared shift once. Treating the two
arms as independent intervals loses that relationship.

Each decision applies to a whole output panel of up to 128
active lanes, both vertical positions of one 2×2 tile, and a
fixed release order of the four common planes. Both positions
must meet the same panel budget. The gate can stop before
issuing any more planes, or issue all four. It uses zero for
the unreleased shift. Three information controls are compared:

1. The realized omission error from the complete-operand
   replay, supplied retrospectively.
2. Symmetric bounds from each lane's actual absolute plane product,
   supplied retrospectively.
3. Interval bounds from the actual minimum and maximum of each
   plane over the active panel, supplied retrospectively.

These are information controls for this release order and
zero-fill rule. Their metadata depends on the archived
contraction and is unavailable for a causal policy in this
experiment. The archive retains the error bounds and realized
errors for all four candidate prefixes.

## Matrix work under the three information controls

The budget below applies to the change from the fully reconstructed
finite Winograd receiver. The 1/64 budget is 1/64 of the maximum
absolute FP64 reference value after ReLU and horizontal difference
on the same panel. A zero reference peak gives a zero allowance.
The original path already has quantization error relative to that
reference. This is measured separately.

| Information at the gate | Budget | Skip at least one plane | Skip all four | K256/N128 issues removed |
| --- | ---: | ---: | ---: | ---: |
| Realized omission | Zero | 25 | 0 | 78 |
| Panel extrema | Zero | 21 | 0 | 66 |
| Realized omission | 1/64 | 34 | 0 | 162 |
| Per-lane absolute products | 1/64 | 30 | 0 | 108 |
| Panel extrema | 1/64 | 22 | 0 | 68 |

Across 45 convolutions, 232 regions and 5,248 tile/panel
decisions, all panel-extrema skips occur in the final sampled
output convolution. Even with the realized omission error
supplied, the earliest successful stop comes after two of the
four common planes. At the 1/64 budget, the panel-extrema guard
removes 68 of the original 454,656 Winograd issues, or 0.015%.
A linear contrast, with no sibling requiring spatial output
and with adapted inverse arithmetic, algebraically eliminates
113,664 of those issues. The experiment does not claim that a
particular FPGA, ASIC or GPU implements either removal.

Under a common final error budget of 1/64 of the FP64 reference
peak, the unchanged routes pass together in 1,366 tile/panels,
only im2col passes in 613, only Winograd in 195, and neither
passes in 3,074. This is a maximum-error comparison for this
tile/panel contract, distinct from the earlier region RMS
comparison. If the modeled selector minimizes issue count
within this budget using the full two-route menu, the panel
guard can replace fifteen full Winograd choices. The two-route
issue sum over the feasible tile/panels drops from 300,488 to
300,446 when the gate is supplied free. The gate uses the
triangle bound on the full Winograd discrepancy and omission;
an actual policy would need both terms before commitment.

A separate service-price control charges one test at the
initial prefix and one after each disclosed plane until a
successful stop. Even if an oracle invokes the panel-extrema
guard only in panels where its issue savings exceed these
charges, it saves twelve issue-equivalent slots at cost one
per test and zero at cost two. These optimistic figures do
not include traffic or overlap losses. Both the placement of
the nonlinearity and the N128 issue granularity matter for
the usefulness of the shared-mode elimination.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49927687426)
checks 1,372 small endpoint cases, verifies the inverse axis
against the retained descriptor, verifies archived input
hashes, and replays 1,333,248 adjacent pairs. The
[index](index.json) binds the three phase records, raw
hosted log, and frozen inputs. The measured discrepancies
describe these fixed arithmetic inputs and the imposed vector
receiver. Test costs are declared service units. Device timing
and energy remain unmeasured.
