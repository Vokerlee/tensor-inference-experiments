# GRN source-retention numerical controls

This capsule preserves six complete100-image ConvNeXtV2 runs and their
independent artifact/state/logit audits, matched-control comparisons, a byte
identity check and a conditional capacity sweep. The checkpoint, fixed
Imagenette subset, fixed INT8 MLP weights and K256 Linear activation queries
match the [preceding experiment](../2026-12-04-code-budget-fixed-weights).

## Compared boundaries

The MLP expands channels, applies GELU, performs global response normalization
(GRN), and projects back. GRN needs spatial channel norms before producing its
output. The oracle replaces the source retained across this boundary with a
reconstructed BF16 or fine INT8 query. INT8 uses current maxima and upward FP32
scales; no activation calibration or training is performed.

The preserved-stat mode computes norms from the current original source and
uses them with the reconstruction. The recomputed-stat mode computes norms
from the reconstruction. Both preserve the original FP32 `addcmul` operation
order. A separate unquantized-order control checks that changing the wrapper
alone preserves the previous W8A8 model outputs byte for byte.

All actual Torch operands remain FP32 reconstructions, and original tensors
remain available for diagnostics. Packed source retention, bank scheduling and
INT32 matrix accumulation are not implemented by these hooks. The study checks
numerical feasibility and declared representation sizes, not a deployed buffer
or hardware energy saving.

## Full-model results

Every row below retains81 correct predictions and all100 native predictions
on this fixed subset. The output is the original1000-class head. These results
do not establish full ImageNet accuracy or universal quality preservation.
Relative logit L2 uses FP64 arithmetic against the native FP32 output.

| Source across GRN | Statistics | Group | Relative logit L2 | Declared source size, MB per input |
|---|---|---:|---:|---:|
| FP32, W8A8 baseline | Original | — |0.023918|34.320|
| FP32 operation-order control | Original | — |0.023918|34.320|
| BF16 | Original | — |0.023846|17.160|
| BF16 | Recomputed | — |0.024193|17.160|
| Lossless exponent32 on that BF16 source | Recomputed |32|0.024193|14.532 mean|
| INT8 | Original |256|0.027922|8.733|
| INT8 | Recomputed |256|0.027524|8.733|
| INT8 | Recomputed |128|0.026312|8.848|

MB means10^6 bytes. INT8 sizes include padded-group scales but compact valid
code values. Fully padded source groups are retained as a separate comparison;
G128 has no channel tails for these GRN tensors. Normalization-state fields,
additional descriptors, transactions and simultaneous workspace need separate
accounting. The lossless row is a counted representation of the BF16 run, not
an additional network-quality run.

Saving original statistics does not consistently improve the final metric.
For INT8 the recomputed-stat variant has slightly lower final discrepancy;
for BF16 the ordering reverses. Intermediate trajectories differ, so local
error summaries are not controlled same-input comparisons across every layer.
Do not assume that preserving one set of statistics orders final quality.

All six runs pass saved-state, mask, label, output, fixed-weight and geometry
checks. Spatial norm computation and actual model execution remain inherited.
The unquantized-order case has zero local GRN error in all1800 calls, and its
complete fine-query logits match the preceding W8A8 case byte for byte.
Across seven campaigns including that parent, twelve repeated native/weights-only
controls are byte-identical. All original and changed channel norms, selected
normalization ratios, bounded source/output samples, logits and masks are kept.

## Strong lossless and finite-capacity controls

The existing exponent32 codec preserves BF16 sign/mantissa and uses max-relative
exponent categories with byte escapes. The count includes packed12-bit fields,
two-byte maximum headers, uint32 offsets, a terminal offset and escaped exponent
bytes. Actual encode/decode roundtrips cover the first input in all18 layers in
each BF16 run; existing codec tests cover finite signed patterns and tails.
The other99 inputs per layer use exact format counts rather than stored packets.

For the first GRN source,56×56×384 values give:

| Representation | Retained bytes |
|---|---:|
| Raw FP32 |4,816,896|
| Raw BF16 |2,408,448|
| Lossless exponent32 BF16, across100 inputs |2,044,192–2,085,664|
| Compact INT8 G256 |1,229,312|
| Padded INT8 G256 |1,630,720|
| INT8 G128 |1,241,856|

At an **illustrative2MiB capacity**, the lossless representation fits all100
inputs when only its encoded data are counted. Reserving4KiB still fits all;
reserving16KiB fits97; reserving64KiB fits none. INT8 fits all under those
reservations. A smaller streaming workspace could retain the lossless format;
this sweep does not prove a minimum workspace or that INT8 is required.
All18 layers have full capacity/reservation records, including larger and
smaller capacities. Changes in weight reuse, output ordering, codec ports and
producer/consumer quantization groups remain outside the capacity count.

INT8 source zero fractions are only6.12% at G256 and5.56% at G128 in these
runs. A plain zero mask plus nonzero INT8 bytes would expand these source
streams before additional indices/metadata. Post-GELU placement does not imply
that simple sparse storage is beneficial.

## Reproduce

Use the existing pinned modern-model environment and cached checkpoint/data.
The six producer sources are retained in the experiment history. For a new
G128 numerical run:

```sh
.venv/bin/python scripts/probe_cpu_code_budget_vision.py --weights-int8 \
    --per-class 10 --cases fine8 --grn-storage recomputed \
    --grn-storage-group 128 --output results/grn-g128-replay
.venv/bin/python scripts/audit_cpu_code_budget_vision.py \
    --evidence results/grn-g128-replay \
    --geometry results/cpu-codebudget-convnextv2-geometry-20261204.json \
    --output results/grn-g128-replay-audit
```

Use `fp32-order`, `preserved`, `recomputed`, `bf16-preserved`, or
`bf16-recomputed` at storage group256 for the other controls. Comparisons declare
`--controls original weights8 --variant-setting grn_storage,grn_storage_group`;
every other campaign setting, checkpoint, image and environment must match.
The capacity script consumes the comparison and accepts explicit
`--capacity-bytes` and `--reserved-bytes` lists.

The original activation-only comparison still passes its default control
checks; that regression record is retained. The parent fixed-weight campaign
comes from the preceding capsule. Current archives preserve the six new
campaigns, all audits, both storage comparisons, capacity sweep and operation-order
binding. Experiments ran sequentially with two CPU threads, bounded memory,
no swap and no new checkpoint/data downloads. Host execution time is not a
target-chip performance measurement.
