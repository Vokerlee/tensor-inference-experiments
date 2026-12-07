# LTX FFN refinement gains survive the fixed-weight-grid ablation

The shared half-step candidate's FFN improvement is mostly a reduction in the
remaining activation/rounding error, rather than cancellation against fixed-W8
error. This strengthens the local numerical result but does not establish a
universal policy, whole-network quality or hardware efficiency.

## References and factor definitions

Reuse all twelve predeclared calls and six policies from the
[bounded actual-weight comparison](2026-12-07-bounded-ltx-refinement.md):
blocks 0/23/47, attention-output and last-FFN projections, steps 0/49, with four
sampled rows each. Sources, prepared W8 banks, quantized outputs, product chains
and work counts reproduce exactly through the existing independent dense
integer oracle. No calls, thresholds or quantizers are fitted for this ablation.

For each sampled call, let `Y_native` be the native-BF16 source/weight product
plus bias evaluated in FP64. Let `Y_W8` use the same unquantized source, the
same prepared per-K256/output-channel W8 grid, and native bias. For `Y_W8`, each
FP64 source/integer-weight product is scaled by the FP32 weight step in FP64;
K groups are added in ascending order, then bias is added. Both are operational
references, not exact real arithmetic or the GPU's native summation order.

The actual policy result `Y_q` uses the previously specified integer correction
and FP32 scale/accumulation/bias sequence. Define:

- `E_W = Y_W8 - Y_native`, the fixed weight-grid error.
- `E_R = Y_q - Y_W8`, the remaining error, including activation quantization
  **and** FP32 retirement/accumulation rounding.
- `C = 2 <E_R, E_W>`, the signed cross term.

Then total squared error is `||E_R||² + ||E_W||² + C`, up to the recorded FP64
evaluation tolerance. Negative `C` represents partial compensation; positive
`C` represents reinforcement. The same decomposition is measured after
multiplying both errors by the fixed captured elementwise gate. That gate is
not recomputed and no residual/downstream trajectory is executed.

All extra receiving products belong to offline validation. They are never
precision-selection work in the proposed runtime algorithm.

## Actual pooled FFN results

Sum statistics only within the six last-FFN calls. The weight term is
13.333509 for every policy because the source and prepared W8 grid are fixed.

| Policy | Remaining SSE | Cross term C | Total SSE |
| --- | ---: | ---: | ---: |
| Affine8, signed or equivalent unsigned | 103.000660 | 0.004865 | 116.339033 |
| Previous two-DIV hybrid | 83.476539 | 0.093514 | 96.903562 |
| Shared half-step, degree4 | 21.419327 | -0.121651 | 34.631184 |
| Uniform symmetric9 | 83.100575 | 0.185596 | 96.619680 |
| Uniform affine9 | 11.416534 | 0.134819 | 24.884862 |

Shared refinement reduces remaining SSE by **74.34%** against the previous
hybrid. Changing the cross term accounts for only **0.35%** of their total-SSE
improvement. That particular pooled gain is therefore not mainly accidental
compensation with weight error. The stronger uniform affine9 control remains
more accurate, with the extra HIGH/offset/egress demands already measured in
the parent study. No work-count result changes in this ablation.

Keep the unfavorable individual result: block47/step49 FFN remaining SSE
increases **8.66%**, and its total SSE increases **3.74%**. The other five FFN
calls improve. Pooled quality does not imply per-call dominance.

## Attention and receiving gates impose separate limits

For the six attention-output calls, the shared policy's remaining SSE is
106.024376 versus 104.301996 for the old hybrid: **1.65% worse**. The fixed
weight term is 107.861804. Under uniform affine9 it represents about 80% of
the total 135.313292 SSE. Further activation precision has diminishing local
benefit under **this** W8 preparation; this is not a universal model property
or a reason to require runtime weight quantization.

The gate diagnostic also shows why the smallest remaining error need not
give the smallest total error after receiving computation:

| Attention policy, fixed gate | Remaining SSE | Weight SSE | Cross term C | Total SSE |
| --- | ---: | ---: | ---: | ---: |
| Uniform symmetric9 | 21.061057 | 76.058004 | -2.407866 | 94.711194 |
| Uniform affine9 | 18.694622 | 76.058004 | 1.729889 | 96.482515 |

Affine9 has smaller remaining SSE but a larger total because the cross term
changes sign and magnitude. Ungated pooled cross terms near zero do not prove
universal error independence. This is a local receiving-gate observation, not
a validated online error controller or a complete-network error bound.

## Verification and next gate

An independent audit constructs a full-K decoded-W8 FP64 matrix per N128 panel,
then computes source products and factor statistics with separately written
equations. This differs from the producer's grouped integer-weight reference.
All 1,179,648 policy output words and 47,185,920 integer words/chains reproduce;
factor statistics agree within a maximum absolute difference of **1.80e-12**.
The two FP64 references have different hashes in all twelve cases because
summation order differs. They are not falsely reported as bit-identical.

Seven focused tests cover equal-error amplification/cancellation, fixed-gate
ranking reversal, undefined zero-norm cosine, invalid inputs, independently
decoded K-group scales and zero-weight outputs. Both actual runs are bounded
to 200MiB/no swap/one CPU, with VmHWM 92,372/108,068KiB and zero OOM events.
No Torch, whole-model loading, downloads or tensor copies are introduced.

The [immutable evidence capsule](statistics/2026-12-07-ltx-error-factors/README.md)
contains every scalar/row factor, identities, sources, tests and resource logs.
These are reused local samples, not new independent inputs. The next mechanism
gate remains reducing the sparse-HIGH/offset representation and service cost
while retaining useful refinement, followed by full-task quality and a feasible
hardware schedule when resource headroom permits. The error identity itself
is established algebra; this ablation is not a standalone novelty claim.
