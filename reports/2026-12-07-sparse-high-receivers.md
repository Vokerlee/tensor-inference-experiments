# Executed sparse HIGH receivers with exact network outputs

The affine9 receiving path now executes zero/sparse/complement routes and dense
fallback on CPU/CUDA. It preserves the dense code grids and numerical result.
All56 frozen SANA calls and12 full-row LTX inputs pass; two complete modified
SANA trajectories also reproduce their dense identities exactly. Work reductions
come with explicit sparse-weight and vector-service demands.

## Fixed controls and outputs

For unsigned nine-bit codes, signed LOW stores the low byte minus128, while
binary HIGH supplies the required256-weighted extension. A source row follows
one of four routes: zero HIGH, a sum of at most the fixed number of weight rows,
a complementary sparse sum plus the prepared column sums, or a required dense
HIGH product. Limits 0/1/2/4 are retained; they are not fitted per network.

Known zero-weight padding is excluded from HIGH support. Sparse sums use INT32;
required matrix products convert their results to FP32 before merging. The
complement term is restored while values are exact integers, before source and
weight scaling. Ordinary integer-center and floating-offset epilogues retain
their original rounding order. No policy/comparator matrix product is needed.

Source classification occurs once per current K/M group and is reused across N
panels. The classifier is host reference inspection, not a synthesized hardware
observer. Equal-degree gathers are batched for functional CUDA execution; host
batching and row padding are distinct from logical array vectors.

The receiving probes retain three controls: ordinary A9, valid-lane mean repair,
and FP32-range valid-lane mean repair. Every limit matches dense FP32 output,
BF16 store and source/grid/offset hashes. Historical SANA outputs match for all
three controls; the ordinary LTX control also matches the earlier CUDA archive.
This covers 816 complete receiving projections and 17,104,896 final FP32 words,
with corresponding BF16 comparisons. Dense comparators are offline validation.

## Array work and added service

The table uses ordinary A9. The three numerical controls have identical route
totals in these frozen samples, which does not imply identical code grids or
unchanged routes in general. LOW work is 96,768 vectors for SANA and 122,880 for
LTX. The reduction denominator is LOW plus HIGH in the dense9bit control.

| Frozen inputs | Sparse limit | Remaining HIGH array vectors | Fewer total array vectors | Sparse W8-row reads | Complement SUMW vector uses |
|---|---:|---:|---:|---:|---:|
| SANA | 0 | 96,768 | 0.00% | 0 | 0 |
| SANA | 1 | 90,063 | 3.46% | 6,705 | 3,195 |
| SANA | 2 | 84,996 | 6.08% | 16,839 | 5,688 |
| SANA | 4 | 77,085 | 10.17% | 44,559 | 9,513 |
| LTX | 0 | 122,880 | 0.00% | 0 | 0 |
| LTX | 1 | 102,024 | 8.49% | 20,856 | 4 |
| LTX | 2 | 81,311 | 16.91% | 62,282 | 12 |
| LTX | 4 | 59,364 | 25.84% | 136,992 | 226 |

SANA includes all 1152 output columns on16 native sampled rows per call. LTX
covers all 256 captured rows/full K/first N128 for12 selected inputs. Limit zero
removes no HIGH vectors in these data. Known zero-tail support changes routing
in synthetic tests, but saves no additional dense HIGH vectors in either the
frozen or complete SANA cases. Preserve that negative result.

At limit 4, SANA adds 5,703,552 bytes of logical W8-row payload and LTX 17,534,976
bytes. These are row-use payloads, not measured SRAM transactions. SUMW uses
are 128-scalar FP32 vectors; a retained column-sum bank needs 512 bytes, with
explicit local service. The archived `prepared_sumw_payload_bytes` field sums
one bank exposure per product invocation; it is not unique or peak allocation.
Source route/count/index bits are counted once separately from product uses.

The LTX totals reproduce the direct limit 4 work in the earlier
[conditional service study](2026-12-07-high-service-frontier.md): 182,244 array
vectors and 136,992 sparse row updates. That study already shows that a slower
vector path or shared argument port can favor limit 0 or 1. This implementation
closes an execution gate; it does not supersede those timing/queue constraints.
It uses no retained HIGH-result cache or history-based reuse.

## Complete two-step SANA gate

The sparse limit 4 backend runs every 1024 spatial row, all 28 blocks and both
original SCM steps. Before intervention, all 56 historical native samples,
final native latent and native repeat prediction/state bytes match exactly.
For ordinary A9 and FP32-range mean repair, every modified call's input,
code/weight/offset grids and output identity matches the dense trajectory.
Predictions, intermediate-state metrics and final latent bytes also match.
Their original 2.7996% and 2.4225% final relative errors are unchanged.

Ordinary A9 executes 6,193,152 LOW and 4,998,681 dense HIGH vectors, with 2,725,479
sparse W-row reads and 588,204 complement SUMW uses. FP32-range mean repair has
4,997,511 HIGH vectors,2,729,214 sparse W-row reads and 588,537 SUMW uses. Total
array-vector reductions are 9.6435% and 9.6529%. These are whole modified FFN
trace counts, not whole-request performance or energy. Final-FFN coverage is
16.964% of denoiser MACs and 3.2123% of cold-request MACs.

## Comparison boundary

A dense HIGH pass can use already-resident weights; sparse gathering requires
weight-row service even when array work falls. More matrix-vector capacity does
not imply spare weight-bank, vector, result-buffer or source bandwidth. Shared
ports can reverse the apparent advantage. Masks, counts, scales, offsets,
partial-result storage and classifier latency/throughput must remain charged.
The bit-plane path is a proposed integer execution contract, not evidence that
an existing BF16/FP8 interface already supports it.

The complement restoration is deliberately explicit in both epilogues. In the
ordinary integer-center case, a stronger implementation can fuse that integer
correction into the existing center term within the exact-integer bound. Moving
it into a floating mean offset can change rounding. Therefore these SUMW counts
must not be treated as an optimal ordinary-affine implementation or an energy
lower bound. No new quantization identity or hardware novelty is claimed.

The receiver proves equality with the selected dense quantized path. It does
not prove equality with native BF16, decoded-image quality, a universal precision
policy or physical energy savings. One prompt/two denoising steps remain the
complete-model quality scope.

## Evidence and resources

298 combined tests pass, including 19 new CPU/CUDA tests with independent dense
INT64 oracles, extreme integer products, ragged support, observed kernel calls,
M1/16/17 and batched M256 execution. Seven changed Python files pass Ruff.
Torch/GPU jobs use a 3GiB/no-swap cgroup, two CPU cores, live 4GiB Windows-free
space guard and GPU allocation fraction 0.5. The summary uses 200MiB/one CPU.
Page reclaim reaches the group cap during text loading, with zero OOM/kills;
per-process resident accounting differs from cgroup page charging. Text loads
separately and is released before denoising. No new model/tensor copies.

The [immutable capsule](statistics/2026-12-07-sparse-high-receivers/README.md)
retains both receiving probes, the full sparse trajectories, all work summaries,
source revisions/hashes and resource records. Frozen probes use the initial
per-row gather implementation; the complete trajectory uses the tested batched
implementation. Both retain the same exact arithmetic and logical work.
