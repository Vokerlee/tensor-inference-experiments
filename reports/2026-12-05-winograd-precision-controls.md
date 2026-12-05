# Higher-precision and zero-aware post-transform F2 controls

The regional linear8 candidate remains a quality/work tradeoff after adding
stronger post-transform controls. A10W8 is more accurate on all 48 retained
operators and needs 221824 actual matrix vectors per input. The regional
candidate uses 203591/207966, about 8.2%/6.2% fewer, but its aggregate prepared
weight-digit bank payload is about 71% larger. Matrix work alone cannot select
the implementation.

## Matched numerical controls

All controls use the same BF16-derived frozen patches, weights, bias and native
FP64 convolution reference as the [current-scale study](2026-12-05-spatial-linear-controls.md).
F2 input/weight transforms are evaluated in FP32 before quantization. Each
coordinate and live channel group of at most 256 elements has a separate
current source scale and prepared per-output weight scale. The positive FP32
step contains absmax divided by the symmetric code limit, rounding upward if
the nearest FP32 step rounded downward. Zero groups use one. The normal-scale
domain matches the established linear8 control; no activation calibration or
clipping is used.

Nine- and ten-bit codes are decomposed into low/high symmetric INT8 parts.
Every nonzero part pair executes through physical K256/N128 windows, including
partial groups and panels. Empty source rows and prepared zero weight parts
issue no product. INT32 reconstruction precedes the source-step and weight-step
FP32 multiplications. Channel groups accumulate in ascending order, followed
by the FP32 inverse and final bias. Wide FP64 products verify each integer group
offline; they are not a runtime decision cost.

## Complete-output quality and executed work

Relative L2 pools squared output errors and reference energies across the 24
operators per input. Values are local operator fidelity, not network accuracy.

| Computation | Relative L2, input 0 / 1 | Issued vectors, input 0 / 1 | Prepared digit banks, bytes per input |
|---|---:|---:|---:|
| Post-F2 A8W8 | 0.018390 / 0.017366 | **110912 / 110912** | **70778880** |
| Post-F2 A9W8 | 0.014059 / 0.013450 | 221824 / 221824 | 70778880 |
| Post-F2 A10W8 | **0.012748 / 0.012110** | 221824 / 221824 | 70778880 |
| Post-F2 A8W9 | 0.015320 / 0.014219 | 221824 / 221824 | 141557760 |
| Post-F2 A9W9 | 0.009403 / 0.009043 | 443648 / 443648 | 141557760 |
| Regional pre-transform linear8 / linear8 | 0.014056 / 0.014027 | 203591 / 207966 | 120913920 |

The earlier 138240-vector post-F2 linear8 denominator was a dense shape
control. Actual zero-aware execution lowers it to 110912; retain that stronger
control in subsequent comparisons. Nine- and ten-bit source codes have the
same two-part occupancy on these samples, so A10W8 improves every operator over
A9W8 at the same measured matrix work and prepared weight banks. This does not
make their packed source storage or scale selection identical.

A9W8 beats the regional candidate on 46 of 48 operators; A10W8 on all 48.
The regional point's smaller issued-vector count must therefore pay for its
larger prepared weights and any source/quantization advantage. Bank totals are
aggregate payloads across the sampled operators, not compulsory transfers or
simultaneous occupancy. Statistics, source representation, digit preparation,
inverse/retirement, compaction, bank ports and programming are separate costs.

These are references rather than proposed new quantizers. More logical source
precision might still fit the same number of INT8 parts, subject to new range
proofs and storage costs. The current 9–10-bit sweep is not a proof of an
optimal higher-precision baseline. Native BF16 F2 and finite-resource schedules
also remain required controls before claiming an energy optimization.

## Independent audit and preserved failed checks

An independent implementation imports no producer quantizer, transforms,
digit executor or output assembler. It reconstructs the fixed transform graph,
all current codes/scales, dense wide integer products, FP32 retirement, actual
part-presence work and bank ledgers. It verifies 176947200 integer group values,
22609920 FP32 output values and 240 quality records, including pooled summaries
and bindings to the regional comparator. All 23 focused tests pass, covering
full outputs, incomplete windows and damaged evidence.

The first probe stopped at an invalid expectation of bit identity with historical
GPU outputs. On the first operator 69886 of 262144 values differed, by at most
9.536743e-7. The corrected probe checks byte identity against a freshly evaluated
established Torch CPU linear8 control instead, and preserves every difference
against the older GPU result. Across the two inputs, 382169/384333 values differ;
maximum absolute differences are 0.0009765625/0.00048828125. The inspected evidence
does not isolate a particular transform or retirement kernel as the cause.
The pooled linear8 quality remains approximately 0.018390/0.017366.

A first audit also rejected a two-ULP pooled-SSE mismatch caused by using a
sequential `+=` loop instead of the producer's builtin `sum`. Python 3.12
[uses compensated Neumaier summation](https://docs.python.org/3.12/whatsnew/3.12.html#other-language-changes).
The corrected audit replays that pooling graph with strict equality. Neither
the numerical output arrays nor the completed producer report was rewritten.
Both failed checks, their original checkpoint/queue metadata and logs remain
in the [evidence capsule](statistics/2026-12-05-winograd-precision-controls/README.md).

## Reproduction

Producer source: `3ad1b386`; completed independent audit: `c32be3f4`.
Maximum RSS: 949316 KiB producer and 820928 KiB auditor. Runs used two CPU
threads, bounded memory and cached inputs, without new model downloads. CPU
duration does not measure target hardware time. All 48 output/scale containers
and per-region errors are retained; parent operands and checkpoint stay
hash-referenced.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_winograd_precision_control.py \
  --source results/spatial-winograd-digits-20261205/report.json \
  --regional results/spatial-linear-linear-quality-20261205/report.json \
  --output results/winograd-post-precision-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_winograd_precision_control.py \
  --source results/winograd-post-precision-replay/report.json \
  --output results/winograd-post-precision-audit-replay
```
