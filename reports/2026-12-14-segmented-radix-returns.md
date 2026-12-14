# Segmented radix returns: finite software-contract validation

Seven candidate frames recovered all requested integer-code results exactly;
three templates were refused. Two explicitly unchecked refused frames produced
wrong results. This validates the declared software model and cases, not a
new general packing method, a neural accuracy result or custom-device behavior.

The first hosted run was successful, with no numerical rerun or local execution:
[run 49336371465](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49336371465),
job `151819216172`, attempt 1. Frozen source
`4626e9e34594aa878ce560d762cb5174d003031b` is retained under
`research/segmented-radix-returns-source-20261214`.

## Computation and exact scope

Each job is an integer-code vector/matrix product with 128 outputs. Several
jobs occupy separate contraction segments of a length-256 FP8 frame. Powers
of two assign their results to different radix positions in each FP32 return.
The output decoder extracts the individual integers using scalar operations.
No extra matrix multiplication forms a safety certificate.

This is arithmetic packing with explicit finite-format conditions. The source
compiler prepares scaled RHS rows and static weight bounds; a current-input
scan collects maximum magnitude and L1 mass, encodes LHS words and checks a
sufficient digit/FP32 mass predicate. Preparation is separate from the live
scan and costs work. The predicate is sufficient, not complete.

The modeled primitive decodes E4M3FN or E5M2, optionally flushes FP8 subnormal
operands and rounds products/additions to FP32 with nearest-even rounding.
The reference runs each original encoded job separately. This models neither
undocumented internal precision nor a physical accelerator. Input/output scale
handling and original network quantization quality are outside the experiment.

## Frozen cases and recorded outcomes

`R` is the recorded per-job absolute-product bound, derived from source norms
and prepared weight norms. `H` is the scaled common-quantum numerator bound.
The latter must not exceed `2^24` for the sufficient accumulation certificate.
The source files define the complete data and arithmetic graphs.

| Case | Job lengths | Format / operand semantics | Recorded R | Recorded H | Result |
| --- | --- | --- | --- | ---: | --- |
| pair128 | 128, 128 | E4M3FN, gradual | 597, 684 | 2,802,261 | Exact |
| pair128_shared | 128, 128 | E5M2, FTZ, shared RHS | 597, 684 | 2,802,261 | Exact |
| triple85 | 85, 85, 85 | E4M3FN, gradual | 57, 55, 57 | 3,749,689 | Exact |
| triple85 | 85, 85, 85 | E5M2, FTZ | 57, 55, 57 | 3,749,689 | Exact |
| pair32_w4a4 | 32, 32 | E4M3FN, gradual | 847, 826 | 3,384,143 | Exact |
| sparse128 | 128, 128 | E4M3FN, gradual | 168, 168 | 86,184 | Exact |
| accumulator_loss | 128, 128 | E4M3FN, gradual | 1, 2688 | 22,020,097 | Refused; unchecked execution loses low unit |
| triple85_ftz | 85, 85, 85 | E4M3FN, FTZ | 57, 55, 57 | 3,749,689 | Refused; unchecked execution changes results |
| six7 | six length-7 jobs | E5M2, FTZ | 5, 4, 5, 4, 6, 4 | 4,605,253 | Exact |
| six7 | six length-7 jobs | E4M3FN, gradual | 5, 4, 5, 4, 6, 4 | 4,605,253 | Refused: template operands unrepresentable |

In `sparse128`, the maximum-only bound is 2688 per job, while the fused L1
bound is 168; the former fails at the selected radix and the latter passes.
This illustrates a classical norm-bound control, not a new sparsity algorithm.

In `accumulator_loss`, the original low result is 1 in every column, but the
unchecked result decodes it as 0. Its exact-real return is not representable
in FP32. Representable operands alone do not guarantee decodable results.

All 128 return words were checked for each of nine candidate executions,
including the two marked negatives: 1,152 words total. All 31 separate reference
jobs supplied their full vectors: 3,968 reference words. Short input lengths do
not provide 128 independent linear functions merely because the port has
128 entries. The length-128 Hadamard-based receiver cases have full-rank
coefficient matrices; the length-7 fixtures use distinct ternary columns.

## Independent verification and retained evidence

The auditor imports no producer/compiler code. It reconstructs the frozen
integer inputs, checks every prepared candidate LHS/RHS byte, derives source
and weight bounds independently, and replays candidate rounding with integer
numerators and ties-to-even arithmetic. FP32 words are decoded as exact
rationals. Separate-reference words are checked against integer products under
their absolute partial-sum bounds. Baseline operand bytes are deterministically
specified by the retained integer codes and frozen encoder; they are not stored
as separate duplicated byte arrays.

Eight injected corruptions were rejected: changed LHS byte, RHS byte, FP32
word, bound, FTZ specification, false admission, shortened reference and missing
case. The generator also preserves a partial record before raising an error,
so a first failure is not replaced by a later clean run.

- [Complete evidence ZIP](statistics/2026-12-14-segmented-radix-returns/evidence.zip):
  12 members, 54,732 bytes; SHA256
  `a20da0d90b3af6c04636c08714b32218a99f0e78f103016ee7fed7596c6a6bb1`.
- [Full hosted log](statistics/2026-12-14-segmented-radix-returns/hosted.log).
- [Source, protocol and member bindings](statistics/2026-12-14-segmented-radix-returns/manifest.json).
- [Frame compiler](../scripts/segmented_radix_returns.py),
  [producer](../scripts/probe_segmented_radix_returns.py),
  [independent auditor](../scripts/audit_segmented_radix_returns.py).

Protocol SHA256:
`18cb23730bf3b91a25560bf7965e8c4b1d0ddb1b8c6f2c8910c406f8e4a016b5`.
All five source-file hashes were recorded before the first CI push and matched
the hosted files. Python 3.12.16 and Ubuntu 24.04 were pinned; no packages,
models, cache, artifacts or paid runner were used. Producer/auditor user CPU
was 0.95/3.71 seconds, wall time 0.99/3.76 seconds, maximum RSS 16,800/18,944
KiB. These are verification resources, not modeled-device time or energy.

## Comparison boundaries

A packed frame performs at most its physical 256-by-128 products. It can expose
more logical results because each result has a restricted numerical alphabet,
not because it computes arbitrary independent FP32 outputs beyond capacity.
Nonlinear output decoding and contraction-segment mixing are outside a model
limited to one source vector and fixed linear output reconstruction.

Scaled or repeated RHS rows require preparation, storage or generation service.
A compact/generated RHS baseline can share backing reads. The live scan,
encoding and result extraction also cost work. A strong direct/vector path and
code-bin accumulation must compete with the array for short reductions.

The physical matrix return is still 128 FP32 words. Expanded outputs can still
require the same final result writes as separate jobs. Decoder throughput or
result-memory bandwidth can therefore remove the apparent issue-count benefit.
The target's RHS ports, accumulator details and vector/result service rates are
not specified by this experiment. No energy or acceleration is inferred.

The E4 underflow/FTZ refusals concern the frozen anchored template. A different
shared power-of-two scale placement can change operand legality; this run does
not compare optimal E4 and E5 layouts or prove an intrinsic format advantage.
That stronger control must be examined before treating these refusals as a
practical limitation. The archive and frozen outcomes remain unchanged.
