# Complete LTX projection controls

`ltx_adaptive_projection.py` executes the complete denoising trajectory and VAE
decode. Inputs are a byte-checked native capture, native positive/negative prompt
tensors, a fixed-weight local projection probe and its independent audit. Every
report names its checkpoint, source commits and input/report hashes. Models are
loaded only from the pinned local cache; no download is performed.

## Matched numerical cases

| Case | Receiving weights | Activations and receiving shape |
|---|---|---|
| `original` | Native | Original monolithic BF16 linear calls |
| `w8-a16` | Fixed W8/POT values, stored exactly in BF16 | Original monolithic calls |
| `w8-panel-a16` | Same fixed values | A16, bounded row batches and N128 panels |
| `w8-a8-rne` | Same fixed values | Uniform contained INT8/POT, nearest rounding |
| `w8-a8-sr16` | Same fixed values | Uniform contained INT8/POT, finite stochastic rounding |
| `w8-adaptive` | Same fixed values | Current residual-gate/range bound selects A8 or A16 per row/panel |

Only the48 FFN output and48 self-attention output projections are changed.
All other model operations initially retain their native implementations. Fixed
weight preparation uses checkpoint values, without activation calibration. Biases
remain unchanged. The monolithic/panelized A16 comparison measures receiving
kernel-shape effects separately from activation approximation.

These are **operand-only** controls: low operands are dequantized to BF16, and
Torch linear kernels perform the receiving products. They do not emulate packed
integer readers, INT32 K256 partials, FP32 partial rescaling or hardware stores.
Those require additional matched numerical controls. The engine is not implicitly
replaced by a hardware timing model.

## Live decisions and disjoint receiving work

For adaptive execution, the wrapper reads the current branch gate and carried
residual before the last projection, and observes current source ranges. Modified
outputs feed subsequent model computations. Native recorded masks are never
replayed as the deployed policy.

Each output panel partitions source rows into complementary A8 and A16 subsets.
Each subset is multiplied once and scattered to its original output coordinates.
The sum of executed receiving MACs must equal the original matrix's MACs. The
wrapper does not calculate both complete outputs and choose afterwards. Gathers,
compaction, panel launches and simultaneous source representations still cost.

The initial gate adapter supports an invocation-wide broadcast gate. It rejects
per-token or differing per-batch gates instead of silently sharing statistics.
Policy statistics retain FP64 for comparison with the numerical reference; this
is not an outward-rounded target implementation. A local residual-relative budget
and row failure probability do not certify final network accuracy.

## Random streams and retained evidence

Activation RNG is separate from the pipeline's initial/decoder noise generator.
Seeds depend on step, projection name and row-batch coordinate. Skipping a whole
unused batch therefore does not shift later activation streams. A used batch
currently generates codes for fallback rows too; generated/useful RNG counters
are reported separately. Hardware counter-based skipping and ideal statistical
independence are not established by this prototype.

Sequential CPU offload keeps the13B model within the research machine's GPU
memory. Parent prehooks may see meta parameters: the wrapper reads gates only
inside the consuming projection, after the parent has been materialized. It
intercepts Accelerate's loaded leaf forward and restores all hooks/forwards on
exit. Fixed weights are prepared before enabling offload.

Each case preserves all50 latent states, decoded frames, per-call counters and
policy grids/masks when relevant. The original case must reproduce every native
latent byte. Metrics against native and fixed-weight references are paired
latent/pixel fidelity, not distributional generation-quality benchmarks. GPU or
CPU-offload execution time is not target accelerator latency/energy.

## Invocation

Run `original` first, then `w8-a16`. Supply their completed output directories as
references to subsequent cases. Sources must be committed before execution:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/ltx_adaptive_projection.py \
    --case w8-adaptive \
    --capture "$TASK_NATIVE_CAPTURE" \
    --prompt "$TASK_NATIVE_PROMPT" \
    --probe "$TASK_LOCAL_PROBE" \
    --probe-audit "$TASK_LOCAL_AUDIT" \
    --reference-case "$TASK_NATIVE_CASE" \
    --weight-baseline-case "$TASK_WEIGHT_CASE" \
    --output results/ltx-adaptive
```

The six inputs are complete evidence directories. Matching report hashes are
checked before running. A different prompt, seed or geometry needs its own
matching native reference; the wrapper does not silently compare unrelated runs.
