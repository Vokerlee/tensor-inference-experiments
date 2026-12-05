# Stronger one-sided precision reaches a W8-limited numerical plateau

Post-F2 activation precision can increase substantially while retaining two
INT8 digit products. On these frozen operators, raising the activation code
limit from8191 to32639 barely changes pooled error. The stronger point therefore
does not establish an improved practical route by precision alone. It provides
a necessary comparator for regional pre-transform quantization and finite-buffer
cost analysis.

## Explicit representation and executed arithmetic

For integer values through symmetric limit32639, balanced radix256 represents
each value by a signed low byte and signed high byte. The low byte may be−128.
The positive maximum is127 plus256 times127, so this is deliberately not the
complete signed INT16 range. Existing symmetric-INT8/radix128 executors and
source packet contracts remain unchanged.

One operand uses that wider representation; the other stays in−127 through127.
Each executed digit dot has physical K at most256 and N at most128. Every
full-signed INT8 dot is an exact integer in binary32 because its sum of absolute
products is at most4194304. The two weighted terms reconstruct in INT32 before
FP32 scaling; their conservative absolute-sum bound remains below INT32_MAX.
The known multiword identity is a baseline implementation, not a novelty claim.

Current per-coordinate/K-group absmax sets a containing FP32 step. Ordered
source and weight scaling, K accumulation and the original FP32 inverse follow.
Unchanged eight-bit operand codes/scales match the previous post controls.
All nonempty digit products and prepared physical banks are counted. Additional
wide binary64 products assert exact reconstruction offline; they are not work
of a proposed runtime controller.

## Complete results

The same48 frozen SANA DC-AE operators and two original captured inputs are
used. Each input covers24 operators with16 regions per operator. Pooled relative
L2 uses summed squared error and reference energy, not averaged layer errors.

| Source limit / weight limit | Relative L2, input0 /1 | Actual matrix vectors per input | Prepared physical bank bytes |
|---|---:|---:|---:|
| 8191 /127, A14W8 | 0.012299 /0.011662 | 221824 | 70778880 |
| 32639 /127 | 0.012295 /0.011662 | 221824 | 70778880 |
| 127 /32639 | 0.013746 /0.012841 | 221824 | 141557760 |

The previous A10W8 control has error0.012748/0.012110 at the same221824 vectors.
The8191 control improves that result; the32639 point then adds negligible pooled
benefit. The latter is slightly worse on input1 and on four of48 individual
operators. These are nonnested quantization grids, so a specific error-cancellation
explanation is not established by this comparison alone.

Raising weight precision instead leaves a larger activation-quantization error
and doubles the prepared bank payload, but retains one source digit. Those
distinct source/weight retention obligations require a complete schedule before
an energy ranking; aggregate prepared bytes are not compulsory physical loads.

The [regional pre-transform screen](2026-12-05-regional-wide-source.md) has
pooled error0.011863/0.011944 at source9 and0.011304/0.011391 at source10, with
fixed original W8. Source9 is better than the stronger post control in one
pooled input and worse in the other. The stronger post control beats regional9
on20 of24 operators per input, regional10 on14/15 and regional11 on11/12.
Regional10/11 improve both pooled errors but their forced-F2 presence counts
are325834/332630 and358946/360658, before direct fallback. Those are not executed
selector counts and cannot be equated to this control's actual work.

Higher-precision two-wide-operand controls could also use four digit terms
subject to their own reconstruction bounds. This one-sided study is not the
complete precision frontier. Existing BF16 controls, runtime quality budgets,
observer/transform costs, prepared representations and finite lifetimes remain
necessary for a useful adaptive policy.

## Independent checks and preservation

Source `d5604760` produced the native report. Independent source `6fe105a3`
regenerates106168320 integer values,13565952 FP32 values,144 metrics and all
work/code/scale identities. It imports no new producer quantizer, radix splitter,
dot executor or tile assembler, reusing only earlier independent transforms and
metric checks. Its signed-byte split is verified across the complete supported
65279-value domain.

Fifteen affected tests pass, including−128, K256, N/K tails, exact INT64 checks
and corrupted integer/work/metric/scale records. Native maximum RSS is865432KiB
and audit827880KiB. Both CPU jobs use cached models and bounded memory; CPU
duration is not target runtime. The
[capsule](statistics/2026-12-05-one-sided-post-precision/README.md) retains all
per-region statistics, full fingerprints, logs and terminal commands. Full new
encoded operands/results are regenerated instead of duplicated.

These are reused frozen operators, not final-network or held-out quality.
Wider source codecs, weight admission, result state, memory ports, runtime
control and target energy are not implemented or measured here. Equal dot
counts also do not imply equal switching activity or energy.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_one_sided_post_precision.py \
  --precision results/winograd-post-precision-v2-20261205/report.json \
  --regional-wide results/regional-wide-source-20261205/report.json \
  --output results/one-sided-post-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_one_sided_post_precision.py \
  --source results/one-sided-post-replay/report.json \
  --output results/one-sided-post-audit-replay
```
