# Protecting a useful output panel before narrowing the others

A matrix operator with several output panels can write the first panel
in the wide format. This panel stays in the final output whether the
remaining panels run wide or narrow. The following comparison uses its
partial RMSNorm sum of squares as information about the reference.
The observation arrives after the wide panel's spatial output. For Winograd
this includes the inverse needed to produce the protected channels.

## A sharp guarantee with a shared subspace

At spatial position \(i\), let \(A_i\) be the length of the common
wide coordinates, augmented by the usual \(\sqrt{n\epsilon}\) term
for a normalization over \(n\) channels. Let \(e_i\) be the squared
difference of the remaining channels before RMSNorm. The squared
distance after RMSNorm, divided by \(n\), is at most
\[
 f_i(e_i)=\frac{e_i}{A_i^2+e_i/4}.
\]
The bound is attained when the two remaining vectors are opposites.
To see this, project the augmented vectors onto the plane of their
difference and the shared orthogonal part. Their angle is widest when
the midpoint lies in the shared coordinates. Both augmented norms are
then equal, leaving the full difference in visible coordinates.

For \(p\) positions and pooled absolute RMS limit \(\tau\), put \(L=p\tau^2\).
The least total unnormalized error energy that could reach this budget is
\[
 \min_{\sum_i \ell_i=L,\ 0\le \ell_i<4}
       \sum_i \frac{A_i^2\ell_i}{1-\ell_i/4}.
\]
The minimizer has \(\ell_i=4(1-A_i/t)_+\), for the single level \(t\)
that makes the sum equal to \(L\). The variational expression is
concave and permutation invariant in the squared protected norms.
Consequently averaging protected energies at a fixed total cannot
reduce the certified radius. For \(L<4\), the weakest position can
absorb the entire budget. A mean protected energy can then overestimate
the safety margin even if that mean is known exactly.

An additional uniform ceiling \(U\) on each \(e_i\) limits this
concentration. The maximizing allocation for a given total residual
energy is found by clipping \(4A_i(t-A_i)\) to \([0,U]\) and choosing
the level for the available energy. A dual evaluation at any positive
multiplier gives an upper bound on the pooled chord. The audit checks
both the feasible allocation and its dual bound. These formulas describe
the full uncertainty set given the supplied energy information. Known
spatial dependencies and native quantizer cells can restrict it further.

## Matched LTX-Video spatial convolution

The input is the frozen [encoded convolution campaign](../2026-12-02-ltx-encoded-convolution-controls).
The replay uses all 105 native conv1 regions from 20 calls, with 32
spatial/temporal positions per region. It uses the two archived finite
INT8 outputs and the common FP64 spatial reference before channel-wise
RMSNorm. In each mode it replaces the first \(h\) native N128 panels
with exact reference values and tries the original narrow values in
the rest. This represents an ideal wide panel. Both modes use the same
layout and precision target. The experiment evaluates every legal
prefix, including all wide. Forty regions have a single panel and
cannot retain a narrow suffix after a wide panel. Forty have two,
twenty have four, and five have eight.

| Absolute RMS limit | Lowering | Exact observed result | Total residual energy | Total and per-site peak | All per-site residual energies |
| --- | --- | ---: | ---: | ---: | ---: |
| 1/128 | Implicit im2col | 102 / 237 | 57 / 127 | 58 / 128 | 61 / 131 |
| 1/128 | Spatial Winograd | 87 / 220 | 46 / 102 | 47 / 105 | 51 / 114 |
| 1/256 | Implicit im2col | 64 / 159 | 26 / 79 | 30 / 88 | 35 / 96 |
| 1/256 | Spatial Winograd | 25 / 115 | 20 / 50 | 25 / 61 | 25 / 65 |
| 1/512 | Implicit im2col | 25 / 105 | 17 / 47 | 23 / 57 | 25 / 60 |
| 1/512 | Spatial Winograd | 19 / 54 | 5 / 28 | 7 / 31 | 9 / 36 |

Each entry gives regions with at least one narrow panel and the sum of
remaining narrow panels at the earliest qualifying prefix. The exact
observed result can qualify an all-narrow path and uses the reference.
The other columns reuse only the protected portion of the reference
to calculate \(A_i\), and use hindsight error energies to test how
much information of the stated form would suffice. These are bounds
on the opportunity with the tested narrow values, exact protected
panels and the available oracle. A bound on error from the actual
source is still needed for a controller.

With a total error input only, using the exact individual protected
norms instead of their minimum never changes which prefixes qualify
first at all four tested tolerances and three energy inflations.
A peak cap makes the individual protected norms more useful.
At 1/256, with a factor of two on both error inputs, it keeps 25 regions
eligible with implicit im2col and 14 with spatial Winograd, against
25 and nine using inflated total energy alone. Rounding each protected
norm down to a power of two reduces the peak-based counts to 20 and five
in this scenario. Finer metadata has a measurable role separate from
the error bound it accompanies.

## A source-side control with learned Wan weights

Each of the 48 two-panel input/format pairs uses a fixed decoded
convolution map and the matched temporal contrast lowerings from the
[shared-encoding controls](../2026-12-17-paired-activation-sharing).
Try the first and second N128 panels separately as the protected
part. The other panel's preactivation error is bounded by the
weight-only spectral cap of its map times the squared source
quantization residual, accumulated while encoding. This requires
one squared source residual per term, one protected norm from the
useful wide output, and a scalar decision. It does not require the
computed narrow output. The reference diagnostic uses ideal wide
arithmetic with the fixed decoded map.

At absolute RMS 1/16 with the first panel protected, six of six
Winograd E4M3FN continuations pass in actual arithmetic, and five pass
with a bound using the true tail error energy. The source-side cap
certifies zero. Implicit im2col passes in three of six, one passes
the oracle-energy bound, and zero pass the source-side cap. The
source cap adds no admissions across the 96 panel cases at any of the
tested 1/8 through 1/128 tolerances. An early useful output resolves
part of the normalization denominator. These fixtures still need
more informative bounds on the tail error before an operational gate
is justified.

Array issue work, bank service, weight setup, storage and the wait for
an inverse or FP32 return matter at that gate. The archived per-panel
integer issue counts describe opportunity for the matched narrow
LTX path. They do not measure performance of mixed-width execution,
energy or end-to-end video quality.

## Evidence

The [aggregate LTX run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50089570170)
verifies 2,848 basic and 640 capped geometric controls. The
[Wan source-cap run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50089811869)
checks the 48 two-panel pairs in both head orders. The initial LTX
run agrees exactly on common rows and decisions. The [archive index](index.json)
binds both source snapshots, full reports and all three logs. The
entry points at those snapshots are
`scripts/audit_protected_normalization_radius.py` and
`scripts/audit_wan_protected_output.py`. Each takes `--output` with
a fresh path under `results/`. The second uses the workflow's pinned NumPy.
