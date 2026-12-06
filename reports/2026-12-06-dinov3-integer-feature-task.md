# DINOv3: input precision, task fidelity and integer result widths

The integer microfactor FP4 component extends to a modern visual transformer,
but its smaller source representation creates wider raw integer partials than
POT5. Input bytes and source quantization error alone therefore miss a real
representation tradeoff. This experiment measures numerical behavior and
logical storage alternatives, not a physical energy advantage.

## Matched complete-network task

The pinned DINOv3-small checkpoint uses official 256px preprocessing and average
pooling. All 48 fused-QKV, attention-output and MLP linears change with actual
K256 INT8 products/INT32 sums, a common fixed W8 bank and ordered FP32 scales.
Patch convolution, QK/AV attention products and remaining operations stay
native FP32. Selected linears account for 5,541,986,304 of 6,245,286,912 matrix/
convolution MACs per image, or 88.74%; attention contributes 627,803,136 MACs.
These are operation shares, not energy shares.

The existing fixed 2000-training-image BF16 CIFAR100 gallery supplies cosine 5NN
evaluation. No gallery features or labels enter the quantizer. Query reference
is CPU FP32, distinct from the original GPU BF16 task. One existing test image
per class gives 100 queries; the ten-image pilot is its shuffled prefix, not a
class-balanced subset. Both allocations are exploratory, already used data.

|Case|Correct /100|Same prediction as native /100|Mean relative descriptor L2|
|---|---:|---:|---:|
|Native FP32|71|100|0|
|W8 reconstruction, native FP32 Linear|70|98|0.022926|
|Uniform POT8|70|98|0.051164|
|Uniform POT6|66|79|0.230038|
|Uniform POT5|56|51|0.568987|
|Nonbinary linear5|64|73|0.365587|
|Integer microfactor FP4|70|77|0.259942|
|Shared lattice proxy|67|76|0.257471|
|Range-only FP4/POT5|67|71|0.333110|

FP4 lowers descriptor error relative to linear5, with a 4.38% smaller proposed
source layout, but uniform6 has lower descriptor error still. Close recognition
counts do not establish preservation of network behavior: FP4 changes 23 native
predictions. No equivalence, population-accuracy or winner-selection claim
follows from this 100-image constructed task. Each modified graph generates its
own subsequent activations; these are not identical source tensors across cases.

## Expanded source codes affect the receiving sums

Every integer case emits 20,671,200 padded N128 frames in the full 100 run. A
stored FP4 value can expand to magnitude 120 on its fine common integer base;
POT5 codes have magnitude at most 15 on a coarser scale. Consequently FP4 need
not have the narrowest integer products, despite its four-bit source alphabet.

|Case|Proposed source layout, decimal MB|Raw frames fitting INT16|Raw partial payload, decimal MB|After exact common-factor division, decimal MB|
|---|---:|---:|---:|---:|
|Uniform POT8|849.398|68.052%|6137.149|6137.149|
|Uniform POT6|638.928|98.841%|5322.489|5322.489|
|Uniform POT5|442.804|99.243%|5311.846|5311.846|
|Nonbinary linear5|461.829|99.119%|5315.143|5315.143|
|Integer microfactor FP4|441.612|71.854%|6036.551|6017.692|
|Shared lattice proxy|448.090|84.261%|5708.272|5702.512|
|Range-only FP4/POT5|465.666|71.084%|6056.910|5347.383|

The source layout counts one encoding per invocation, including its declared
headers; it is not repeated LHS traffic for every output panel. Partial payload
counts every emitted integer frame under this explicit retirement model. These
columns cannot be added into a physical traffic or energy total without a
legal reuse/port schedule. POT5 already uses its stronger LOW4/sparse-extension
layout; FP4 saves only 0.27% source bytes against that control while increasing
raw partial payload by 13.64%.

The passive observer computes each existing source row's common power-of-two
factor and measures the resulting exact integer-dot division. It issues no new
matrix multiplication and does not replace model outputs. For the range-only
case, the INT16-frame fraction rises from 71.084% to 97.900%. This is an opportunity
for representation normalization, not an implemented physical codec or a
bit-exact alternative FP32 retirement pipeline.

Payloads select 256/384/512-byte INT16/24/32 containers per padded N128 frame.
All observed frames fit INT24, giving a 7,937.741 MB fixed-INT24 payload baseline;
the fixed FP32 interface capacity is 10,583.654 MB. Table values exclude modes:
one byte per frame adds 20.671 MB. Separately 64-byte-aligning each tagged frame
adds 1,322.957 MB to its payload. The normalized form additionally charges 3.758 MB
for one shift byte per source row/K group. Original source scales, prepared
per-column weight scales, reader indexes, queues and decoder service remain
separate costs. Zero rows are not assigned an arbitrary free shift.

Prepared weight scales here are nonbinary and vary by output column. A narrow
raw integer does not establish a common binary grid for its scaled FP32 output,
nor compressibility of an accumulated FP32 prefix. The target's output remains
128 FP32 scalars per vector; downstream storage compression leaves that port
unchanged. Exporting unscaled integer dots requires a different interface and
scale/context delivery.

## Residency and stronger comparisons

For batch1, every selected layer has 261 rows, including five special tokens.
The largest whole-layer FP32 output payload is 1,603,584 B, below the 2 MiB result
SRAM budget. Hypothetical BF16 LHS+RHS payloads peak at 1,981,440 B, below the
shared 2 MiB argument budget; padded I8 operands peak at 990,720 B. Prepared scales
and source headers are separate, as are double buffering and programming.
These hypothetical BF16 capacity bounds do not change the measured CPU FP32
arithmetic reference.

Thus this model does not itself force an output spill to general memory.
Compare legal internal K retention or immediate accumulation before crediting
compressed partial storage. The existing
[integer-partial codec](2026-12-04-lossless-integer-partials.md),
[exact FP32 feedback study](2026-12-04-exact-accumulator-feedback.md) and
[producer coordinate normalization](2026-12-06-producer-coordinate-stream.md)
are stronger internal controls than raw materialized INT32 alone.

Known [VS-Quant](https://arxiv.org/abs/2102.04503v1) already combines live vector
scaling with two-level scales. [MIAO](https://arxiv.org/abs/2611.19722v1) co-designs
product and stage-dependent accumulator precision through calibrated search;
[MGS](https://www.eecs.harvard.edu/htk/static/files/2026-ipdps-natesh-kung-kong.pdf)
implements guarded narrow accumulation. Generic scale mixing, narrow sums and
integer factor extraction are not established new contributions here. Their
different arithmetic, preparation and storage boundaries remain explicit.

## Evidence and validation

[Complete 1.77 MB capsule](statistics/2026-12-06-dinov3-integer-feature-task/README.md)
preserves 990 descriptors/task outputs, all per-query metrics, per-layer counts,
histograms, source hashes and bounded execution logs. Native outputs repeat
exactly and original weights remain unchanged. The independent NumPy auditor
recomputes gallery votes/metrics, checks source Git blobs, geometry and count
arithmetic. All 34,560 shared pilot-prefix FP32 descriptor values match exactly.
An initial overly strict FP64 similarity assertion failed at approximately 1e-15
across evaluator batch sizes; it is preserved and corrected with 1e-12 tolerance
only for those evaluator similarities. No model output was altered.

Twenty-eight affected tests pass, including independent INT64 dot oracles,
no-extra-product instrumentation, untouched output bits, gallery/checkpoint
binding and descriptor-based task metrics. The audit does not replay every
hidden activation or reconstruct the W8 bank. No checkpoint download, GPU
timing, hardware cycles, native four-bit throughput or energy is measured.
