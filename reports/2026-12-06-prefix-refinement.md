# Early trial rejection preserves the old adaptive result with less encoding

An actual chunked encoder reproduces all 48 frozen A9/S8 operator outputs while
avoiding 10.84%/10.33% of encoding visits relative to a zero-aware lazy frontend
that completes every fine trial. A width-dependent carry budget also produces
an interesting aggregate cost/error point, but some individual layers regress.
The first result is a stronger implementation baseline; neither establishes
novelty, target energy savings or unchanged complete-network quality.

## Actual causal encoder and its boundaries

The current row's range and containing symmetric A8/A9 steps are known before
encoding. The reference supplies them from established encodings; the causal
encoder does not consume those complete candidate codes. It reads original
FP32 values in 128-element chunks, computes fine RNE codes, retains an I8 LOW
trial and a bounded overflow mask, and accumulates the carry count. As soon as
the count exceeds the budget, it stops the fine trial and re-encodes the held
original row into the exact A8 grid, also in chunks. No result is released to
the receiver before the row's mode is final.

This monotone early exit is an established algorithmic principle. It changes
the work needed to implement the old decision, not its selected codes. It does
not use an additional receiving product, another row, activation calibration
or a model-specific precision map. Zero rows skip both encoders; a zero budget
bypasses the fine trial. Steps, ordinary range observation and control remain
necessary. A ninth overflow in the first chunk stops after 128 values, whereas
one at index 128 requires all 256 fine values. No within-chunk saving is granted.

For K256, held source, LOW trial and mask contain 1024, 256 and 32 bytes.
Scalars, counters, metadata service, simultaneous rows, ports and queue schedule
are additional. NumPy arrays/Python objects are reference storage, not a
synthesized SRAM layout. The earlier full-trial work count was already zero
aware: the saving below does not add credit for skipping zero rows again.

## Executed unchanged-policy control

The same 48 sampled SANA post-F2 operators, two development inputs and fixed W8
weights are used. Fixed budget 8 reproduces historical source/step/integer/
final-output identities and every metric. Relative output L2 remains
0.01416474/0.01387586 for the two inputs. The proposed native9 single-pass
control consumes the same bounded codes; a second matrix pass or VPU weight
gather is not credited as its baseline. A binary64 product independently checks
the exact integer group before the established FP32 scale/K/inverse/bias graph.

| Fixed S8 obligation | Input 0 | Input 1 |
|---|---:|---:|
| Fine values actually encoded | 6216448 | 6285568 |
| Coarse values actually encoded | 3973152 | 3861376 |
| Total actual encoding visits | 10189600 | 10146944 |
| Complete-trial lazy comparator visits | 11427872 | 11316096 |
| Fine visits avoided | 1238272 | 1169152 |
| Rejections before completing fine trial | 9674 | 9134 |
| Nonzero-weight repair products | 32603602 | 33488479 |

Each value visit is a normalization/rounding opportunity; counts are not target
cycles or energy. A frontend evaluating a whole K256 row simultaneously cannot
obtain this intra-row early exit. Range collection may share or compete with
encoding and memory service. The fraction of total inference energy spent in
encoding is not established, so a 10% encoder-work saving is not a 10% inference
energy saving.

Packets use the already checked full-range index/bitmap codec. Even S8 rows can
use a bitmap on short K tails, reducing source headers to 265433/267276 bytes
from the earlier list-only 266533/268412. That small byte difference is a codec
control and is not attributed to early rejection.

## Full-consumer-width budget candidate

For each K group and full output width N, the tested budget is
`min(K, floor(ratio*K/N))`, with one global ratio from 8, 16, 32, 64, 128 and 256.
The hypothetical ratio prices an additional encoding value relative to a
resident-weight repair product. It uses full N rather than a single N128 panel,
because a source row is reused across outputs. This is a simple cost surrogate,
not a new principle, calibrated chip energy or an actual optimum: early-trial
length, metadata, LOW/partial-sum activity and resource service also matter.

All six global variants and fixed S8 are actually executed. Other historical
symmetric A8, full A9 and zero-point8 controls are inherited and hash bound;
they are not claimed to be re-executed in this run.

| Policy | Relative output L2, input 0 / 1 | Worst layer ratio to S8, input 0 / 1 |
|---|---:|---:|
| Fixed S8 | 0.01416474 / 0.01387586 | 1 / 1 |
| Width ratio 8 | 0.01417513 / 0.01389001 | 1.23889 / 1.27388 |
| Width ratio 16 | 0.01406839 / 0.01346026 | 1.11931 / 1.14463 |
| Width ratio 32 | 0.01406090 / 0.01345250 | 1.07503 / 1.05310 |
| Width ratio 64 | 0.01405959 / 0.01345059 | 1.04528 / 1.03661 |
| Width ratio 128 | 0.01405913 / 0.01345001 | 1.02930 / 1.01998 |
| Width ratio 256 | 0.01405913 / 0.01345000 | 1 / 1 |

Ratio 16 improves 14 layers per input, worsens two and leaves eight unchanged.
The regressions are `conv_in` and `up_blocks.4.0.conv`. Its total encoding visits
are 9932416/9901440 and its nonzero-weight repairs 31085967/31743452, both lower
than fixed S8. Source headers increase to 306079/306959 bytes, while repeated
N-panel headers slightly decrease to 800810/806014 bytes. This is a concrete
aggregate tradeoff, not uniform dominance. Local regressions do not prove a
changed network will lose task quality; the point is retained for a complete
model test rather than selected or rejected solely from pooled/layer norms.

Ratio 8 removes about 65% of repair products but increases encoding work and
has worst-layer growth of 23.89%/27.39%. Ratio 32 uses fewer encoding visits
but about twice as many repairs as fixed S8. All variants retain 110912 array
vectors per input. Equal matrix counts do not imply equal LOW or partial-sum
switching energy. Full A9 with the same compressed packets is also a mandatory
quality/one-encoding-pass comparator.

## Independent checks and preserved evidence

The independent auditor imports neither the new prefix encoder/budget function
nor its receiver/counters. Complete historical-grid codes and a cumulative-count
oracle independently determine stopping; an older independent parser checks
saved headers. Scalar panel loops check actual zero-weight repair opportunities
and the declared compact-tail framing model. Binary64 products and the fixed
FP32 retirement reconstruct all selected final outputs and per-region errors.

It checks all 336 cases: 125239296 source values, 247726080 integer outputs,
5919898 header bytes and 31653888 final values. Shared old grid, source/W8 and
inverse conventions remain explicit. All 123 affected tests pass.

The [capsule](statistics/2026-12-06-prefix-refinement/index.json) contains both
complete reports, 48 compact numeric containers, actual visits/seen degrees/
modes/headers, source and per-region errors, complete aggregate tables, logs and
reproduction commands. No checkpoint, operand or full output copies are added.
Reproduce with `probe_prefix_refinement.py` and `audit_prefix_refinement.py`,
the bound parent evidence and existing captures. Hardware service, complete-model
quality and novelty remain separate gates.
