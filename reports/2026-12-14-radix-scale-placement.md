# Exact scale placement with prepared-weight constraints

Seven of eleven frames were admitted and reproduced their integer-code
references exactly. A common power-of-two offset rescued both previously
refused E4 underflow/FTZ layouts. At the frozen radix, fixing prepared RHS
scales could prevent an otherwise legal placement. A common offset did not
repair the explicit FP32 significance-loss example.

The first hosted run passed:
[49343728814](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49343728814),
job `151845738724`, attempt 1. Source
`786bbbae748c8a0d05892f3401e343a095fdbc9b` is retained under
`research/radix-scale-placement-source-20261214`.
No numerical rerun or local numerical execution was performed.

## Question and declared arithmetic

The [previous gate](2026-12-14-segmented-radix-returns.md) anchored operand
scales to one template. This gate keeps its original integer products and
uniform radix but synthesizes legal exact operand shifts. It tests a finite
software contract, not custom-device semantics or a new general packing method.

Each job has 128 integer outputs; separate jobs occupy disjoint contraction
segments within an FP8 frame of length 256. With radix `B = 2^b`, job index
`j = 0, ..., q-1` and span `S = (q-1)b`, the product shift is `S-jb+c`.
The common offset `c` changes the physical scale without changing the integer
results recovered by the decoder. LHS and RHS shifts can be negative.

Every nonzero operand must be exactly representable in E4M3FN or E5M2 and
normal, because these eleven cases request operand FTZ. Products and additions
use the declared FP32 nearest-even model. This does not establish an actual
accelerator's internal accumulation behavior.

The solver derives each integer domain's exact shift interval from its odd
significand width, extreme magnitudes and least set-bit exponent. It then
intersects common-offset constraints. An optional mode fixes cached RHS
shifts. Another mode uses the constant all-normal INT4 construction `c=-12`
for numerical codes in `[-7,7]` and span at most 24.

Preparation collects static weight norms and encodes the RHS. The reference
wrapper pays a second static encoding pass when reusing the old validator.
The unchanged current-input helper fuses max/L1 statistics and LHS encoding.
No additional online GEMM provides the admission certificate. This does not
prove that a different policy choosing the radix from current statistics can
still emit operands in the same pass.

## Frozen frame outcomes

`H` bounds the absolute accumulator numerator in its common integer quantum;
the sufficient certificate requires `H <= 2^24`. A dash means no candidate
was compiled because the requested placement was infeasible.

| Case | E4/E5 | Placement | c | H | Recorded outcome |
| --- | --- | --- | ---: | ---: | --- |
| triple_free | E4 | free | -4 | 3,749,689 | Exact; rescues previous FTZ refusal |
| six_free | E4 | free | -8 | 4,605,253 | Exact; rescues previous range refusal |
| pair_cachedraw | E4 | RHS shifts fixed at zero | -6 | 2,802,261 | Exact |
| triple_cachedraw | E4 | RHS shifts fixed at zero | — | — | Empty common-offset interval at b=8 |
| precision_loss | E4 | free | -1 | 22,020,097 | Refused by mass guard; unchecked loses low unit |
| cached_invalid | E4 | fixed RHS shifts 7, 0 | — | — | Fixed RHS violates operand FTZ contract |
| pair_normal | E4 | constant normal INT4 | -12 | 3,384,143 | Exact |
| six_normal | E5 | constant normal INT4 | -12 | 4,605,253 | Exact |
| int5_free | E4 | free, actual code 15 retained | 0 | 3,441,660 | Exact |
| int5_free | E5 | same integer data | — | — | No exact source-domain shift |
| sparse_normal | E4 | constant normal INT4 | -12 | 86,184 | Exact; effective exponent S+c=-3 |

For `precision_loss`, the legal unchecked execution decodes low result 1 as
0 in every column. A shared power-of-two scale cannot restore a lost
significand bit at that fixed radix. This is not a claim that every possible
encoding of those same integer results fails.

Odd code 15 requires four significant binary bits. It is exact in E4M3FN,
whereas no power-of-two placement makes it exact in E5M2. The E5 case retains
a BF16 reference and explicitly has no direct FP8 reference or candidate;
it does not round to a different integer problem.

These are fixed-radix outcomes. Variable field widths, another uniform radix
and legal job permutations were not executed here. In particular, the cached
triple refusal is not an impossibility result over all layouts or all current
source bounds. Correlation between reachable outputs can also make the mass
guard conservative.

## Independent checks and complete evidence

Ten integer domains, both formats, both FTZ modes and 97 shifts per setting
gave 3,880 interval-membership checks. The independent oracle decodes the
native codebooks rather than calling the new interval solver. This finite
check is not a mechanized proof of the general interval formula.

The auditor imports no production/compiler modules. It reuses only the
unchanged independent bitfield, rational FP32 and data oracles. It checks
offset feasibility by enumeration, every raw candidate operand byte, every
raw BF16/FP8 reference operand word, all complete 128-word result vectors and
integer references. Candidate accumulation is independently replayed using
integer numerators and ties-to-even rounding.

The audit recorded 1,024 candidate FP32 words, 4,096 BF16 reference words and
3,840 FP8 reference words. Eight corruptions were rejected: changed domain
endpoint, common offset, cached shift, LHS byte, BF16 RHS byte or return word,
false admission, and a missing case. Partial failure records are retained
before errors propagate.

- [Complete evidence ZIP](statistics/2026-12-14-radix-scale-placement/evidence.zip):
  14 members, 112,653 bytes; SHA256
  `0a910a44b131234371464c58ac79de1bdb8845ee90bfbab1ee6505fb9acd28e6`.
- [Full hosted log](statistics/2026-12-14-radix-scale-placement/hosted.log).
- [Source, protocol and member bindings](statistics/2026-12-14-radix-scale-placement/manifest.json).
- [Placement compiler](../scripts/radix_scale_placement.py),
  [producer](../scripts/probe_radix_scale_placement.py),
  [independent auditor](../scripts/audit_radix_scale_placement.py).

Protocol SHA256:
`d17c10166e0e79f96bdc339bfb26388bf74297cdcf2948798952ee1a51a47715`.
All eight source bindings were frozen before the first CI push. The previous
five source bindings and earlier capsule remain unchanged. Python 3.12.16 and
Ubuntu 24.04 were pinned; no packages, models, cache, artifacts or paid runner
were used. Producer/auditor user CPU was 0.88/2.77 seconds, wall time 1.95/2.85
seconds and maximum RSS 19,476/25,328 KiB. These are verification resources,
not target-device latency, speedup or energy.

## What remains unresolved

Free scale placement and an existing fixed RHS bank are different capabilities.
A legal re-encoding still costs preparation, storage or generation service.
Selecting fields from live observations can also require source buffering or
another read. Those costs are not measured by this finite arithmetic gate.

Packing does not reduce required useful products under a same-format,
fully zero-gated baseline. It can reduce padded issues and traffic on the
128-FP32 return interface; decoding still expands the requested outputs.
Final result-memory service can remain unchanged or dominate. Strong controls
include direct/vector execution, code-bin accumulation, lossless narrower
result storage and early quantization/fusion when the reference permits it.

The target RHS ports, accumulator, decoder throughput and energy coefficients
are unknown. No device energy, neural quality, adaptive-controller equivalence
or practical advantage is established by these eleven cases.
