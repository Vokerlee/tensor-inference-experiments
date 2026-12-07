# Early state exponents preserve the sampled actual-max FP16 outputs

A conservative exponent selected before the receiving multiply reproduces all
twelve actual-max scaled-FP16 final output hashes. No nonzero value is rounded
to zero by the candidate in these samples. This closes a numerical feasibility
gate for moving scale selection earlier. It is not a proven physical-latency,
energy or novelty result, and ordinary FP16 remains a strong simpler control.

## Algorithm and available information

Work on one K256/N128 group and one activation row. The selected integer query
is q, its source scale is s_x, integer weight codes are w_kn, and per-output
weight scales are s_wn. Source/weight scaling follows the existing FP32 order.
Weight-only preparation stores L=max_n sum_k abs(w_kn) and T=max_n s_wn in a
proposed aligned 8-byte context header. Neither quantity uses activation data.

A fine query has abs(q_k)<=510. A coarse query has q_k=l_k+c with signed-byte
l_k, so its bound is Q=max(abs(c-128),abs(c+127))<=255. The mode, center c and
s_x are already current source headers; no new source reduction is needed.
Let F(x) denote correctly rounded binary32 arithmetic. Form

`B_group = F(F(float32(Q*L) * s_x) * T)`.

The integer product Q*L is at most 16,711,680, exactly representable in FP32.
The triangle inequality and monotonic rounding bound every computed weighted
partial's absolute value, including correctly rounded subnormals. This is a
standard norm bound, not a new theorem or statistical prediction.

For decoded OLD state p_n, obtain P=max_n abs(p_n) from a prefetch, or P=0 for
the first group. Before executing the new multiply, form B=F(P+B_group) and
choose e=floor(log2(B))-14; use e=0 if B=0. Store the new nonterminal FP32
state v as FP16(v*2^(-e)) plus I16 e, and reconstruct using 2^e. This keeps the
normalized bound below 2^15, allowing FP16 rounding headroom. Nonfinite bounds
or reconstruction overflow are explicitly unsupported; no raw fallback is
silently allocated. The last K group and bias are not feedback-encoded.

`before_product()` runs before `multiply()`. The new state's actual maximum,
error factors and actual-max control encoding in the saved report are offline
validation diagnostics, never the current exponent selector. No receiving
controller GEMM or per-network activation calibration is introduced. This
moves a dependency; it does not eliminate the cost of the old-state reduction.

## Actual twelve-call result

The [immutable capsule](statistics/2026-12-07-early-partial-header/README.md)
preserves all data, executed sources, tests and resource records. Calls retain
blocks 0/23/47, steps 0/49 and two projection roles with four sampled rows each.
All original call dictionaries and four previous stored-state controls match.
The independent auditor imports no producer or early-header module and derives
exponents using a separate log2 formula. It checks 196,608 new output words,
14,976 header/prefix records, original integer products and stored controls.
Sixty-four focused tests pass, including corrupted header/factor/output cases.

| Role, six calls each | Pre-store SSE versus native-weight reference | Final BF16/native SSE | Bound / actual maximum: median / p99 / maximum |
| --- | ---: | ---: | ---: |
| FFN | 32.272457 | 41.820404 | 8.796 / 92.960 / 435.925 |
| Attention output | 217.050677 | 253.186109 | 8.440 / 57.860 / 121.468 |

Every candidate final hash matches actual-max scaled FP16, and every encoded
prefix reconstruction matches its same-state actual-max control. Measured
normalized subnormal and underflow-to-zero counts are both zero. Conservative
range overestimation therefore does not harm these outputs. Power-of-two
scaling preserves normal FP16 relative precision; it does not preserve all
subnormal cases or supply more significand bits. Tests retain an explicit
small-value counterexample where conservative scaling loses a nonzero value.

The [stored-state report](2026-12-07-partial-state-storage.md) retains the full
quality comparison: FFN pre-store error beats older shared-input/FP32-state
34.631184, but final BF16/native error is about 1.06% worse than its 41.380415.
Strong affine9 remains more accurate with different correction work. This is
not a matched-task Pareto improvement or evidence of complete-video quality.

## Costs and comparison boundary

Across the samples, 59,904 nonterminal vectors are stored. Payload writes are
15,335,424 bytes and exponent-header writes 119,808 bytes; reads equal writes.
The header algorithm observes 7,471,104 OLD-state values (128 per noninitial,
nonterminal update), and performs 59,904 integer bound products, two FP32 bound
products per row, scalar bound additions and exponent queries. Proposed
8-byte weight headers account for 119,808 bytes over the per-call context
visits. This is neither a unique global load count nor physical SRAM traffic.
No new-output range scan is used by the selector. The fixed array output is
still 128 FP32 values/512 bytes, not a 16-bit widened output interface.

Old-state prefetch/reduction must finish before the new output's encoding.
Prefetch may require retaining a decoded 512-byte vector earlier than the
ordinary update schedule; latency overlap and this storage are not free.
Actual-max encoding instead needs a new-output reduction/holding path. Price
both under the same port schedule, tags, queues and concurrency. The existing
capacity ledger does not reserve an arbitrary extra prefetch queue and cannot
be silently reused as proof that M256 fits this new schedule.

Ordinary FP16 has no range observer or exponent header and supports all current
samples. Therefore, equality with scaled FP16 does not establish an advantage
over ordinary FP16 here. Broader finite ranges, underflow, actual service timing
and full-task validation determine whether early scaling is useful. Do not
invent a deployment benefit from successful arithmetic alone.

Both bounded runs finish without OOM or host-guard violation, but hit the
200MiB cgroup cap and trigger memory reclaim. Producer/auditor VmHWM is
214,176/123,984KiB; preserve the actual logs rather than asserting no pressure.
No GPU, Torch, model download or tensor copies were used. Larger full-network
runs remain inappropriate under current host-disk headroom.

## Relationship to prior work and next implementation question

[PsumQuant](https://proceedings.mlr.press/v306/hwang26a.html) already predicts
live output scales using learned input projections and compares max-observer
holding costs. [HBQ](https://arxiv.org/html/2609.00450v1) connects online compressed
state to larger tiles and fewer reloads. The
[partial-sum disclosure](https://patents.google.com/patent/EP4109341B1/en) already
includes FP16/BF16 encoding. [MGS](https://www.eecs.harvard.edu/htk/static/files/2026-ipdps-natesh-kung-kong.pdf)
uses guarded narrow internal accumulation, a separate mechanism from lossy
retired-state storage. Neither runtime scale selection nor a norm bound alone
is a new contribution. The concrete calibration-free service/quality tradeoff
still needs stronger prior-art and implementation comparison.

A possible next variant carries an upper bound derived from stored FP16
exponent fields into the next state header, avoiding old-state FP32 max/prefetch
in the controller. It must pay the extra metadata, post-encoding small-exponent
reduction, header commit latency and any underflow. Merely feeding back the
previous conservative exponent risks growing bounds; it is not an accepted
implementation. Retain the current variant and all simpler controls.
