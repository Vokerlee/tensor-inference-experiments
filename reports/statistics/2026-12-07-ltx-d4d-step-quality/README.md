# Fixed mean–delta projection controls on a complete native LTX step

[index.json](index.json) binds the complete report executed at clean revision
`e58a4775`, retained on `origin/dev`. No new weights, activation or output arrays
are persisted. See the [comparison](../../2026-12-07-ltx-affine-step-quality.md)
and the [independent-branch evidence](../2026-12-07-ltx-affine-step-quality/README.md).

The established [Diff4Diff transform](https://arxiv.org/html/2611.36272v1)
encodes paired activations as mean and **full** conditional-minus-unconditional
difference. Each coordinate uses the existing current-group quantizer. After
shared projections, reconstruct both branches using half the difference, then
add the original bias. This is a fixed-method control adapted to the present
W8/A8/A9 grids; it is not a reproduction of the paper's host quantizers or
benchmarks and is not a new transformation.

## Measured scope

First reproduce the complete native step21 latent bytes. Then execute three
more complete48-block passes: unquantized-source W8, A8/W8 and A9/W8, each with
the fixed branch transform. Only self-attention output and FFN last projections
change,96 per pass; other operations remain native BF16. The original prompt,
step20 input latent, CFG3.0 and complete Euler schedule match the earlier study.
Native transformer/guided/latent identities and all96 weight-grid hashes agree
between campaigns.

Quantization uses general containing FP32 range scales, not POT or fitted
activation calibration. Mean/difference arithmetic is FP32 before encoding;
inversion occurs after ordered FP32 K-group accumulation and before one bias
addition/native BF16 store. Fixed transformed-source and inverse buffers are
host functional state; this does not implement a bank-feasible array feeder.
Transform scalar operations are recorded separately from required products.

Each projection records both coordinate-space and reconstructed-branch source
errors, plus a guidance-weighted source proxy. These are offline source metrics,
not model-output guarantees or implemented hardware estimators. Different
variants encounter different modified intermediate states. Do not compare
coordinate-space error sums as if all variants used the same basis/data.

## Reproduction

Use existing pinned checkpoint, native parent/prompt and the successful CUDA
receiver gate. Fresh destinations and explicit process/disk guards are required.
No command downloads a model.

```sh
.venv/bin/python scripts/replay_ltx_native_step.py \
    --parent results/ltx-portable-native-projections-v2-20261202 \
    --prompt results/ltx-portable-native-prompt-20261202 --step 21 \
    --cuda-receiver results/cuda-affine-real-receiver-20261207/report.json \
    --projection-modes d4d-w8 d4d-a8w8 d4d-a9w8 \
    --output results/fresh-ltx-d4d-step
```

## Resources and limits

[Resources](resources.json) and actual [logs](logs/) preserve the full run,
23 focused and224 combined passing tests. The run uses3GiB/no swap/two CPUs,
half the GPU allocator and a live4GiB Windows-host disk guard. As in the
independent-branch study,103,421,681,920 parameter bytes are streamed over four
passes; this is I/O/load volume, not added disk usage. Only one block plus common
parameters is resident. Host high-water mark is1,798,468KiB; page-cache pressure
reaches the3GiB cap with974,185 max events and zero OOM/kills.

This evaluates a single existing short clip/prompt and one step. No full
quantized trajectory, decoded-video quality, target timing, producer/RESULT
port implementation or physical energy is measured. Retain the unfavorable
A8 result as well as the small favorable A9 result.
