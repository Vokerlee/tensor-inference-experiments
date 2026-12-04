# Fixed INT8 weights, full-model controls and conditional source traffic

Seven campaign records preserve the corrected 100-image ConvNeXtV2 experiment,
the initial rejected artifact audit, its complete replay and two byte ledgers.
The checkpoint, fixed input subset and numerical environment match the
[preceding activation-only study](../2026-12-04-code-budget-vision).

## Numerical contract

The 36 MLP Linear weight matrices use independent symmetric INT8 vectors along
K256 for each output channel. Their FP32 scales round upward from the current
weight maximum divided by127. This preparation uses no activation calibration.
Other weights, biases and non-Linear operations remain unchanged.

All quantized operands are reconstructed as FP32 before ordinary Torch Linear
execution. These are full-model numerical controls, **not INT32 partial-product
accumulation, packed engine execution or accelerator energy measurements**.
Independent NumPy/safetensors checks cover every saved weight code, least upper
FP32 scale, padded tail and reconstructed identity. The separate output audit
checks labels, logits, masks, totals and shape inventory, while inheriting actual
model execution and intermediate activation decisions.

The baseline is81 correct predictions on100 fixed Imagenette validation images
using the original1000-class head. This small subset does not establish full
ImageNet accuracy, significance or universal safety. Tolerances below concern
the additional source change relative to the fine INT8 query on each current
input; they are not final-network error bounds.

| Policy | Correct /100 | Native prediction agreement /100 | Coarse whole-model logical MAC share | Relative logit L2 vs native |
|---|---:|---:|---:|---:|
| Original |81|100|0|0|
| Weights INT8 only |81|100|0|0.01612|
| Weights INT8 + fine activation INT8 |81|100|0|0.02392|
| Uniform activation INT4 |79|89|93.407%|0.52771|
| Adaptive INT4, tolerance1/4 |78|92|58.429%|0.27976|
| Adaptive INT4, tolerance1/8 |81|100|7.657%|0.04576|
| Adaptive INT6, tolerance1/16 |80|99|60.578%|0.04463|
| Prune codes up to2, tolerance1/8 |81|99|0|0.09981|
| Adaptive INT4 + pruning, tolerance1/8 |79|97|7.744%|0.10708|
| Uniform activation INT6 |79|97|93.407%|0.11638|
| Phase-rotated INT4,1/12 groups |80|99|7.853%|0.08431|
| Phase-rotated INT6,2/3 groups |80|98|62.316%|0.08546|

All guarded source-store diagnostics report zero violations. This does not
prevent interactions between changes in different layers: the combined policy
loses two correct predictions although either constituent loses none in this
sample. The INT6 result also changes after introducing quantized weights.
Keep the unfavorable comparisons; do not infer independent error accumulation.

## Retained artifact failure

The first run used `weights8.npz` both for prepared weight vectors and for the
weights-only output case. The latter overwrote the former. The independent audit
rejected its checksum; the original report and failed-audit record remain intact.
The corrected source uses `fixed-weight-vectors.npz` and repeats the complete
experiment. Every output and selection array in all12 cases matches the first
run byte for byte. The regenerated weight archive also matches the originally
intended archive checksum. The corrected run passes the full independent audit;
the initial rejected audit is not silently relabeled as successful.

## Why logical coverage is insufficient

The byte ledger uses actual audited masks. It declares one source consumption
and one final FP32 Linear result write, with FP32 scales per group. Adaptive
variable widths carry one mode byte; uniform, phase and pruning modes require
no width tag. Pruning keeps dense INT8 storage. Separate variants count compact
channel tails or full K256 padding, transient or persisted summary arrays, and
within-call packing or independently aligned transactions of32,64,256 bytes.

For **compact tails and transient summaries**, encoded bytes give:

| Policy, INT8 weights | Source-byte reduction vs fine INT8 | Reduction including one fixed FP32 result write |
|---|---:|---:|
| Uniform INT4 |49.014%|9.960%|
| Adaptive INT4, tolerance1/4 |21.727%|4.415%|
| Adaptive INT4, tolerance1/8 |1.200%|0.244%|
| Adaptive INT6, tolerance1/16 |12.397%|2.519%|
| Adaptive INT4 + pruning |1.213%|0.247%|
| Uniform INT6 |24.507%|4.980%|
| Phase INT4 |4.086%|0.830%|
| Phase INT6 |16.342%|3.321%|

Persisting summary fields can erase the strict INT4 source-byte saving. Uniform
controls have no observer cost. The unpriced work includes range discovery,
reduction trees, buffering, all RHS traffic, partial sums, VPU passes and bank
conflicts. Stream packing requires a legal combiner/schedule; source/code widths
do not establish supported multiplier modes, clock gating or lane throughput.
The fixed FP32 output edge is not removed by narrowing the next Linear input.
None of these conditional two-edge fractions is a measured energy saving.

## Reproduce

Use the pinned existing modern-model requirements and cached checkpoint/data.
The corrected producer source is `d0cf77ed043e23bea3a324592cacae6e0af67dd3`.
No checkpoint or dataset download occurs in this driver.

```sh
.venv/bin/python scripts/probe_cpu_code_budget_vision.py --weights-int8 --per-class 10 \
    --cases fine8 uniform4 budget4-t2 budget4-t3 budget6-t4 prune2-t3 \
    hybrid4-prune2-t3 uniform6 phase4-1of12 phase6-2of3 --output results/w8-replay
.venv/bin/python scripts/audit_cpu_code_budget_vision.py --evidence results/w8-replay \
    --geometry results/cpu-codebudget-convnextv2-geometry-20261204.json \
    --output results/w8-replay-audit
.venv/bin/python scripts/analyze_code_budget_traffic.py --evidence results/w8-replay \
    --audit results/w8-replay-audit --coarse-width uniform4=4 \
    --coarse-width budget4-t2=4 --coarse-width budget4-t3=4 \
    --coarse-width budget6-t4=6 --coarse-width hybrid4-prune2-t3=4 \
    --coarse-width uniform6=6 --coarse-width phase4-1of12=4 \
    --coarse-width phase6-2of3=6 --output results/w8-replay-traffic
```

The CPU campaign used two threads, a1800MiB memory limit and no swap; its maximum
RSS was1,163,868KiB. These host resource measurements are not target-chip costs.
Archive manifests retain the full reports, logits, masks, weight vectors and
failure/replay evidence. Checkpoints remain reproducible external dependencies.
