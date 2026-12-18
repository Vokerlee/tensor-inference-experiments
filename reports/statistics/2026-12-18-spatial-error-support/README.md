# Directional error information at a common convolution receiver

This audit asks how much information about the uncoded convolution's
error is needed to choose a return format against a common reference.
It reuses the 35 matched regions from 20 LTX conv1 calls and the nine
return policies from the [spatial precision credit audit](../2026-12-18-spatial-precision-credit).
Both banked implicit im2col and Winograd with a local inverse deliver
spatial FP32 panels to the same unweighted RMSNorm. The reference
is the archived binary64 convolution and the same normalization.

## What the observer learns

For reference panel $x$, uncoded result $y$ and decoded
return $y+d$, the pre-normalization error is $y-x+d$.
In addition to the size of the two error terms, its squared norm
contains the signed cross term $2(y-x)^\top d$. The receiver
error is a monotone function of this squared distance when the
reference and decoded output norms are given. Those norms incorporate
the RMSNorm regularizer.

The magnitude control uses the archived reference and upstream
error energies and bounds the cross term by Cauchy–Schwarz. The
radial method also uses the exact component of the upstream error
along the known uncoded result, recovered from the same energies.
The signed observations add group means of upstream error, with
groups of 128, 32, 8 or 2 channels per N128 panel. After the group
projection, the part of the uncoded result orthogonal to the groups
supplies the radial direction. On the remaining subspace the
unknown error rotates with a fixed radius. The two support endpoints
follow by aligning it in either direction of the candidate residual.
The bounds are exact for the declared independent continuous panel
sets, up to numerical evaluation. They can be conservative for a
specific convolution's attainable errors.

The post-receiver triangle control receives both true residual
norms and drops their cross term. The candidate-aligned query
receives the exact common-reference verdict for one ambiguous mode
from the archive. With row energies known, this answer requires
only one mode-specific weighted dot product per region in principle.
Computing the answer generally still needs information about the
upstream result. Both the upstream energies and the signed
projections come from archived results.

## Resolution of the mode menu

At common-reference tolerance 1/128, all methods admit 35 direct
regions and 27 Winograd regions in this menu. Their smallest
certified return payloads across those regions differ:

| Information used | Implicit im2col | Winograd |
| --- | ---: | ---: |
| Magnitudes | 618,752 B | 740,480 B |
| Magnitudes and native result direction | 612,480 B | 737,568 B |
| Native result and 16 group directions per panel | 611,328 B | 737,568 B |
| Native result and 64 group directions per panel | 601,024 B | 674,056 B |
| Native result and up to two exact candidate queries per region | 585,216 B | 672,128 B |
| Measured full-reference menu | 585,216 B | 544,288 B |

These are return bytes only. They exclude transport, acquisition,
storage and processing of observer information. As an illustrative
budget, even four bytes per group direction would cost 73,728 B if
the 64-direction Winograd signatures were sent only for the 288
panels in the five regions where they improved the selected policy.
The aggregate return saving over the radial control is 63,512 B.
This comparison assumes an already known set of useful regions,
and does not establish that rounding the signatures to four bytes
preserves the diagnostic bound.

The radial intervals classify 233 of 315 direct candidate cases
as safe, 35 as impossible and 47 as unresolved at 1/128. For Winograd
the split is 134, 48 and 133. The targeted protocol skips impossible
cases and queries unresolved choices cheaper than its safe fallback
in payload order. At most two queries per region reproduce the direct
minimum with 26 exact verdicts across 35 regions. The same limit uses
39 verdicts for Winograd and recovers only 65,440 of its 193,280 B
gap to full reference access. With no cap the protocol finds the
menu optimum and uses 91 verdicts in the Winograd sample. At 1/256
its two-query policy recovers only 4,064 B of the 251,840 B gap.
A limit on the number of scalar answers alone therefore gives very
different results for the two lowerings.

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50214087044)
includes 23 directed controls, 70 path/region cases, 630 evaluated
return candidates and 2,240 query trials. The
[first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50213780613)
reproduces all common upper bounds and measured risks. The
[archive](index.json) binds 96 frozen source and capture objects and
both logs. The audit measures numerical eligibility and counts
return payload under each observation model.
