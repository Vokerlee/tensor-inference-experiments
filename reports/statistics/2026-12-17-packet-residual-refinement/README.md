# Packet residual refinement across fixed receiving operators

A low-precision matrix product can keep its partial results and add a
narrow correction. For a source packet $x_j$, its decoded first digit
$q_j$, and a nearest-even INT8 encoding $c_j$ of the residual
$x_j-q_j$, the corrected contribution is $W_jq_j+W_jc_j$.
A second strategy chooses before issue to substitute $W_jx_j$.
For a full K256 packet both consume two modeled issue slots, given
two K128 issues for the wide substitute. A packet of at most 128
values needs only one slot in the wide route.

## Checking the receiver error after one local change

Use the [packed projection certificate](../2026-12-17-receiver-partitions)
with signed group sums $z$ and residual energy $E$. All groups
nest within physical operand packets. Its scaled numerator can
be written $z^\top Gz+aE$ with static $G$ and $a$.
If a change in one packet gives differences $d$ and $\delta$ to
the group sums and energy, the change in the numerator is
$2d^\top Gz+d^\top Gd+a\delta$. Maintenance of $Gz$ makes the
first two terms local to the changed group indices when scoring a
candidate. The subsequent update to $Gz$ uses the affected columns.
Two changes have mixed difference $2d_i^\top Gd_j$. Small exhaustive
controls observe both signs and verify the integer update against
rebuilding the original certificate.

The greedy policy bases its order on the certificate update. A control
orders packets by the reduction in source residual energy. Independent
exact matrix products validate the corrected or replaced candidates.
The selector consumes signed sums and energy, not those audit products.
A source-side bound tests before any issue, and a separate policy uses
the already issued candidate's norm. All arithmetic here is exact
decoded arithmetic with the fixed receiving coefficients.
Timing, FP32 rounding when combining partial results, and numerical
effects of additional vector nodes require separate checks.

## Same-budget results on captured GEMM

There are 48 rows in a K768/N128 fixed W8 GEMM. Uniform narrow needs
three issues per row and uniform wide needs six. The post-issue test
can reuse the already completed narrow result. The columns count
how many rows stop after the indicated number of residual corrections.

| First encoding and relative RMS | 0 | 1 | 2 | 3 | Total issues | Uniform wide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8, 1/64 | 5 | 29 | 7 | 7 | 208 | 288 |
| E4M3FN with power-of-two scale, 1/64 | 0 | 6 | 39 | 3 | 237 | 288 |
| E2M1 with power-of-two scale, 1/16 | 0 | 0 | 0 | 48 | 288 | 288 |

These totals exclude metadata, preparing a second digit, retaining
activations and filter blocks, and extra FP32 accumulation service.
For these cohorts, source-energy ordering gives the same stop-count
histograms as the incremental certificate. At E4M3FN, 1/64, all 48
unrefined outputs already meet the true tolerance. The 93 correction
issues enable certification. At E2M1, 1/16, 25 of the original
outputs pass, 20 further outputs meet tolerance with one greedy
correction and the last three with two. The tested certificate
requires three on all rows, which exhausts the matrix issue savings.
This gap measures the opportunity for stronger information.

When all decisions are required before issuing a product and the
unresolved route goes directly wide, neither selective strategy
improves on the 288 issue baseline at the INT8 and E4M3FN 1/64
targets. At INT8 1/16 both selective policies cost 276 issues.
The difference between 237 post-issue and 288 pre-issue E4M3FN
issues comes from information available after observing a product.

## The convolution lowering changes the useful precision choices

On 48 matched SANA fragments at the local readout and INT8 relative
RMS 1/64, 33 unrefined pairs both meet tolerance, seven meet it only
with implicit im2col, five only with Winograd, and three meet it
with neither. At the horizontal difference, the corresponding
counts are 25, one, 11 and 11. The post-issue certificate at the
horizontal difference admits two for im2col and five for Winograd
without corrections. These comparisons use a shared exact receiver
target for the pair and route-specific activation encodings.

A dense command count for these fragments has four K256 im2col
packets. In 46 out of 48 they also fit four K128 issues, thus there
is no K-width saving in those cases. All examined Winograd fragments
have sixteen packets that already fit K128. These are geometry
diagnostics and do not determine full-network or full-array
occupancy. The Wan temporal contrasts retain separate encoded
packet counts and native schedule descriptors. A diagnostic
packet cannot be counted as one native command solely by its length.

The [banked LTX comparison](../2026-12-17-ltx-banked-lowering-schedule)
measures a different boundary with full physical scheduling, including
the result-lifetime and filter-refill trade-off. The current replay
establishes how quantizing and repairing the two different encoded
operands changes the error passed to the same numerical receiver.

## Reproduction

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50044296618)
stopped when the assumed equality of encoded packet count and native
command count failed on the temporal contrast. The distinction is
retained in the corrected replay. The
[completed run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50044577967)
checks 3,888 exact controls, 199 geometries, 1,008 format/source rows
and 43,104 scheduled candidate states. The [archive](index.json)
binds both run logs, the final data and 106 source and input objects.
