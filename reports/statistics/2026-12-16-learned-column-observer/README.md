# Approximate column classes on learned receiver weights

The [structured control](../2026-12-16-gemm-joint-rms-bounds/README.md)
used four repeated column classes to recover a useful RMS bound
from signed input sums. This experiment uses two learned matrices.
The [matched archived ConvNeXtV2 fc2 panel](../2026-12-04-spatial-cohort-capacity/README.md)
has 128 outputs and 768 input channels, with paired source rows,
weights and bias. The stored reconstructed W8 fc1 expansion has
768 outputs and 192 input channels. It supplies a separate
geometry control without matched source rows. Each matrix has
as many distinct columns as input channels.

We partition columns into equal-size groups. The observer retains
their signed sums and absolute masses, and optionally input
energy. Exact dyadic class means supply a center norm through
a small precomputed Gram matrix. We bound the residual using
either group radii and absolute masses or a spectral bound on
the residual applied to the energy left after class centering.
The audit checks that all residual columns in each class sum to
zero under the stored mean representation. It compares with
independent coordinate intervals and a scalar whole-weight
spectral error bound.

## Geometry and routing

The table gives ConvNeXtV2 fc2 results. The residual bound is
the ratio of the residual Gram row-sum bound to the corresponding
whole-weight Gram bound. The routing columns count intersections
with fixed 32-lane windows and K256 input blocks. They do not
count physical bank reads or cycles.

| Partition | Classes | 32-lane window incidences | K256 block incidences | Residual bound ratio |
| --- | ---: | ---: | ---: | ---: |
| Contiguous groups of 32 | 24 | 24 | 24 | 0.916 |
| Groups of 32 formed within 64 lanes | 24 | 48 | 24 | 0.929 |
| Contiguous groups of 8 | 96 | 96 | 96 | 0.845 |
| Groups of 8 formed within 32 lanes | 96 | 96 | 96 | 0.744 |
| Unrestricted groups of 8 | 96 | 681 | 279 | 0.661 |

Confining the eight-lane classes to their 32-lane windows
improves the residual bound without increasing either
incidence count. Unrestricted grouping reduces the residual
bound further at much higher routing fan-out. The center
norm requires 300 symmetric Gram products for 24 classes
and 4,656 for 96 classes per fully observed vector, plus
the bias terms for a reference. Separate observations by
K block can increase the arithmetic needed to compare
precision masks. These counts describe the proposed observer,
with no assumptions about an actual implementation's
overlap or clock rate.

## Numerical admission

The paired receiver test uses 48 evenly sampled archived
source rows converted to BF16. Each of three K256 blocks
can be narrowed independently with signed 4- or 8-bit
integer codes, giving 336 nonempty masks per width.
The test imposes a recomputed RMSNorm receiver on the
exact-lattice fc2 result, including bias.

| Width and tolerance | Exact visible RMS passes | Passes with any tested compact bound |
| --- | ---: | ---: |
| 4-bit, 1 / 32 | 5 / 336 | 0 / 336 |
| 4-bit, 1 / 64 | 0 / 336 | 0 / 336 |
| 8-bit, 1 / 32 | 336 / 336 | 0 / 336 |
| 8-bit, 1 / 64 | 336 / 336 | 0 / 336 |

The same reference lower bound applies to each of a row's
seven masks. At 8 bits, unrestricted groups yield a
positive lower bound for 37 of 48 rows, but it never
exceeds 1.27% of the exact reference energy. Even
substituting exact reference energy, the best tested
class-energy control passes only 8 of the 336 8-bit
masks at 1 / 64. Both sides of the numerical certificate
therefore leave substantial slack. Improved class geometry
alone does not reproduce the structured control's gain.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49798001550)
reconstructs both learned matrices, checks ten partitions
and their exact residual Gram bounds, and verifies all
672 quantized cases. The [archive index](index.json)
binds the captured inputs, evidence and source snapshot.
The RMS receiver is a diagnostic on saved data. The study
does not validate native fc2 downstream behavior, task
accuracy, silicon timing or energy.
