# Code-determined overlap error and ambiguous source error

The [adjacent-tile Wan replay](../2026-12-18-convolution-overlap)
decomposed rounding error into a shared spatial source perturbation
and a disagreement among repeated source uses. This experiment
asks which part is already determined by ordered operand codes
and what sign-separated residual sums can add.

We retain the same 12 captured regions from six calls and three
trained convolutions. Each region has two adjacent temporal
Winograd tiles with two overlapping frames. The arithmetic uses
the same fixed decoded W8 filters, no bias, and FP64 diagnostic
contractions. Activations use symmetric power-of-two steps at
4, 6 or 8 bits.

## What the ordered codes determine

Let $Gx$ be the vector of spatial occurrences gathered from the
shared input $x$, including fixed zero padding. Let $T$ transform
each tile, $P$ project occurrence vectors onto those consistent
with one padded source, and $z$ denote the decoded ordered codes.
The transformed rounding residual is $r=z-TGx$.

$$
(I-P)T^{-1}r = (I-P)T^{-1}z.
$$

The equality follows from $(I-P)G=0$. The inconsistency term is
fixed by the codes and scales. The full error can still vary in
the shared-source subspace. The initial replay found no change
in the inconsistent output contribution when trying equal-code
swaps. The extended replay checked that the whole bias-free
linear contrast contribution of that component is invariant
while the total error can vary.

### Exact overlap check at the operand interface

For a tile $(a,b,c,d)$ use the plane coordinates
$(z_0,z_1,z_2,z_3)=(a-c,b+c,c-b,b-d)$. The following
expressions give twice the discrepancies in the two shared
source coordinates of adjacent left and right tiles.

$$
\begin{aligned}
2(c_L-a_R)&=z_{L,1}+z_{L,2}-2z_{R,0}-z_{R,1}-z_{R,2},\\
2(d_L-b_R)&=z_{L,1}-z_{L,2}-2z_{L,3}-z_{R,1}+z_{R,2}.
\end{aligned}
$$

The checker evaluates them on the exact integer lattice by
aligning dyadic steps from the nonzero packets. This uses
shifts, additions and zero tests. No filter multiplication is
needed to test these equalities. The known zero padding is
checked separately in the projection used by the full replay.

| Code bits | Nonzero lanes, first / second equality | Nonzero tap packets, first / second equality | Sufficient signed accumulator bits, first / second equality |
| ---: | ---: | ---: | ---: |
| 4 | 12,441 / 12,227 | 78 / 78 | 10 / 10 |
| 6 | 15,601 / 15,584 | 78 / 78 | 12 / 13 |
| 8 | 16,888 / 17,023 | 78 / 78 | 14 / 15 |

Each equality covers 27,648 lanes in 108 tap packets over the
12 regions. The largest observed exponent separation among
active packets of an equality was four. These widths cover
all legal input code values under the observed active steps.
The count concerns the two operand overlap equations, not
device timing or the error after the learned filter.

## Equal codes can give different full errors

At one spatial tap, pair source-channel trajectories with
identical code vectors on all eight native planes. Swapping
the complete trajectories preserves the overlap, fixed padding,
steps, ordered narrow codes, and the unordered native residual
trajectories. It therefore preserves the candidate result. It
can change the reference and the full error when the fixed
filters apply different coefficients to the two channels.

For each region, the replay picks the channel with the
largest absolute observed raw contrast error and chooses
disjoint swaps that raise or lower the error on that channel.
This is a retrospective witness construction. It found
different full linear errors in 12, 12 and 10 regions at
4, 6 and 8 bits, respectively. In Wan call 98, position 11702,
8-bit swaps put the relative error of temporal contrast after
RMSNorm at 6.22% and 6.64%. These two legal inputs straddle
the 1/16 tolerance, with identical candidate output, steps
and packet residual multisets. This is a distinction at the
sampled vector cut and gives no prevalence estimate for the
decoder.

## Support from sign-separated error budgets

A fixed linear contrast can be folded through the overlap
projection and inverse operand transform into coefficients on
the actual plane residuals. With one shared half-step, the
positive mass attains its largest contribution by filling
lanes in descending order of coefficient, up to a half-step
per lane. The negative mass fills in ascending order. This
gives exact scalar support in the continuous product model
with fixed signed masses. The vector radius formed from the
resulting intervals further relaxes joint realizability across
output channels.

The signed-mass radius was narrower than the plain per-lane
box in the tested cases. Its median ratio to the predecessor's
spatial-energy spectral radius was 2.98, 2.85 and 2.73 at 4,
6 and 8 bits. It beat the spectral radius in zero of the 36
region and width combinations. The observed linear effect was
about 1% of the signed-mass radius in the median at each width.
These are bounds on the inconsistency component of a raw
linear contrast and do not bound the full error through
RMSNorm.

The required observations become available after quantizing
each packet. The overlap check for a pair of tiles waits for
the relevant planes of the later tile. Neither a verified
input equality nor a completed-region error bound gives a
rule to issue the earlier tile at low precision. The audit
does not measure device energy, device time or full-model
quality.

## Evidence

The [initial sign-mass run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50223269602)
tested the packet support and attempted to change the
inconsistency at fixed codes. The
[full-error replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50223581838)
established the feasible distinction, and the
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50223747561)
added the integer checks. It passed 60 controls and 36 region
and width combinations. The [manifest](index.json) binds 40
source and input objects, all three logs and the final capsule.
