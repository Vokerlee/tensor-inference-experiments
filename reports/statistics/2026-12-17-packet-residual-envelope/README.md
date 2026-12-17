# What packet observations reveal about the receiving error

The replay uses 48 captured fixed-W8 GEMM rows, six matched
Wan temporal contrast panels, and 48 matched spatial SANA
fragments for each hardware convolution lowering. It compares
decoded exact weight maps for A8 and A4 activations. Transformed
Winograd weights are kept exact to isolate activation encoding.
The paired comparisons use the same source regions and
receiving outputs. SANA retains partial channel fragments,
so no native N128 scheduling cost is assigned to it.

The encoder's groups stay fixed. Smaller observer packets
collect finer energy summaries without changing the existing
codes. The declared wide and narrow prices use K128 and K256,
respectively, and a 256 B narrow LHS data path. These are
finite arithmetic and modeled issue experiments.

## What packet energies can certify

Write \(t_j=\|\delta_j\|^2\) for the residual energy in
packet \(j\), with linear map \(A_j\) to the receiving cut.
Let \(G_j=A_jA_j^{\mathsf T}\). Over independent packet
spheres the exact worst receiving error norm is

\[
 L(t)=\max_{\|v\|=1}\sum_j\sqrt{t_j v^{\mathsf T}G_jv}.
\]

A chosen unit direction gives a feasible adverse residual
by aligning each packet with \(A_j^{\mathsf T}v\). The
mixed-density relaxation replaces \(vv^{\mathsf T}\) by
any positive semidefinite matrix of trace one. A convex
combination of output directions may bound the worst case
without itself yielding an adverse source. The replay keeps
these two quantities distinct.

For static packet weights \(c_j>0\), the condition
\(\sum_j G_j/c_j\preceq I\) proves
\(L(t)^2\le\sum_j c_jt_j\). Runtime packet energy
comparisons use a small bank of shift profiles selected from
weight geometry and synthetic packet sizes. The exact
spectral ceiling for each rounded profile is verified using
a dyadic factor proposal and an exact absolute row-sum bound
on its factorization residual. This preserves the inequality
even if the approximate factor is inaccurate. Upward
rounding packet energy mantissas to eight bits preserves all
388 full-bank admissions across the checked grid.

## Adding a signed source moment

A signed sum in each packet gives a known receiving lift
\(b=Bz\) and a remaining per-packet residual energy \(u_j\).
For tail maps \(Q_j\), choose coefficients with
\(M=\sum_jQ_j/c_j\prec I\). Completing the square gives the
certificate

\[
 \|A\delta\|^2\le b^{\mathsf T}(I-M)^{-1}b+\sum_jc_ju_j .
\]

The first term can be evaluated as a small quadratic form
over \(z\), with its matrix prepared offline. A dyadic
approximation to the inverse solve proposes that matrix.
The exact solve residual and a lower bound on
\(\lambda_{\min}(I-M)\) certify its upper enclosure.
For compact storage, round the symmetric quadratic matrix
and add outward diagonal corrections from the rounding
residual's absolute row sums. This preserves its PSD
majorant property. Sixteen-bit static coefficients leave
the dynamic energy and score accumulator widths separate.

For A8 and observation packets at the physical K256 limit,
these are selected receiving-cut comparisons. All admission
counts use the observed-output sufficient test for the
indicated relative error target.

| Fixture and receiving cut | Tolerance | Realized pass | Packet energy bank | Signed bank or energy bank |
| --- | ---: | ---: | ---: | ---: |
| Fixed-W8 GEMM | 1/32 | 48/48 | 29/48 | 35/48 |
| Fixed-W8 GEMM | 1/64 | 48/48 | 0/48 | 1/48 |
| Wan implicit im2col, temporal contrast | 1/16 | 2/6 | 0/6 | 0/6 |
| Wan Winograd, temporal contrast | 1/16 | 4/6 | 0/6 | 0/6 |
| SANA implicit im2col, local spatial output | 1/32 | 46/48 | 1/48 | 5/48 |
| SANA Winograd, local spatial output | 1/32 | 47/48 | 8/48 | 17/48 |

Finer 64- and 32-value energy observations still admit none
of the 48 GEMM A8 rows at 1/64. At the physical packet width,
every one of those rows has a compatible adverse residual in
the spherical abstraction. The A8 median squared bound at
the GEMM cut is 29.42 times actual squared error with the
energy bank and 23.60 times with the combined bank. In the
tested GEMM and Wan service sweep at 512 and 2,048 scalar
slots per tick, none of the policies beats the corresponding
always-wide control. At 2,048 slots per tick and 1/32 the
GEMM energy bank costs 402 modeled ticks across the 48 rows,
the combined bank costs 366, and always wide costs 288.
The 1/16 GEMM energy-bank policy ties always wide at 288.
The model charges residual scans, the weighted score,
candidate issues, and wide retries. Silicon time and energy
remain separate comparisons.

## Ambiguity with unchanged codes and scale

The exact cell test retains one scale-setting lane in each
packet, rearranges the remaining magnitudes within eligible
round-to-nearest-even cells, and checks that requantization
gives the identical candidate, including its adaptive
stride. For an exact signed-sum match it instead permutes
signed residuals within equal observer-sign groups and
leaves rounding ties fixed. It keeps both the exact packet
energy and the signed sums. The returned matrix output
therefore remains identical.

For GEMM A8 all 48 original rows meet the 1/64 target.
The constructive search finds an alternative failing the
same target in 47 rows at identical encoded codes and
packet energies. In 45 it also preserves the eight-bit
significand restriction of the source lattice. In 15 it
preserves the eight-bit significand restriction and every
signed packet sum. These pairs give a limitation for a
deterministic decision based on those observations, on a
declared fixed-weight GEMM computation. The search can
understate the number of ambiguous rows. The convolution
cell counterexamples are in prepared operand space; their
underlying raw inputs may have additional spatial or
transform consistency requirements.

The rearrangements also preserve the entire magnitude multiset
per packet. The signed variant retains the multiset of
signed residuals within each observer-sign class. Additional
histograms or moments that ignore arrangement within those
classes give the same values for the preserved pairs.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50021086409)
checks 30,487 exact and numerical controls and 936
geometry/format/packet rows in 103 learned geometry cases.
It preserves concrete same-code GEMM pairs for all the
counts above. Each example includes original and alternate
values, packet sizes, encoded codes, and observer signs.
The seven hosted snapshots include four successful replays.
All agree on overlapping admission and service decisions,
with some signed bound and witness values varying across
runner numerics. The first three attempts identified a fine
Gram allocation, a numeric JSON type, and an indentation
fault. The [manifest](index.json) binds all attempts, the
final result capsule, and 82 frozen source or data identities.
