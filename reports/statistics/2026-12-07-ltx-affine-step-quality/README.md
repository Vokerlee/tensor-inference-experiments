# CUDA affine validation and complete LTX step interventions

[index.json](index.json) binds three complete statistical reports. Existing
models, native inputs and weights are reused; no new activation/output arrays
or checkpoint copies are persisted. The [interpretation](../../2026-12-07-ltx-affine-step-quality.md)
separates local numerical correctness from complete-step changes and target cost.

## CUDA receiver gates

The first gate executes clean revision `0c22ea30`; the strengthened final
accumulation gate executes `8dd03623`. Both cover twelve existing receiver
inputs, all256 rows/fullK and firstN128 output panel only. Affine9 matches
previous integer, scaled and final FP32 identities. Affine8 matches independent
INT64 products and separate FP32 source/weight scaling; the second gate also
checks ascending-K FP32 accumulation and one bias addition independently on CPU.

Unique coverage is15,728,640 integer words per grid and393,216 final FP32 words
per grid. Repeating the gate does not create independent input coverage.
The selected six weight panels/bias slices are rehashed against the previous
whole-weight receiver; those complete weight scans are not repeated here.
The backend uses signed INT8 products and converts each return to FP32 before
merging integer terms, followed by source scaling then per-column weight scaling.

## Complete step21

Clean revision `2e0c2e77` reenters the saved native after-step20 latent,
reconstructs the original50-step schedule and first reproduces after-step21
bytes exactly. It then executes three further complete48-block passes:
unquantized-source W8, A8/W8 and A9/W8. Each replaces self-attention output and
FFN last projections in every block,96 projections per pass. Other operations
remain native BF16. Each pass gets a fresh scheduler at the same original index.

Weights use the same per-K256/output-column grid in all variants; all96 weight
grid hashes match across them. Source ranges are current-row/current-K256,
with **general upward-containing FP32 scales**, not powers of two or fitted
activation calibration. The unquantized-source W8 reference also changes K-group
accumulation arithmetic, so its native difference is not exclusively weight
quantization. It is not a mathematical error floor.

Native/modified conditional and unconditional predictions, guided prediction,
actual Euler update and latent receive separate FP64 error metrics. Source
statistics/hashes are collected from each variant's own modified trajectory;
they are not a matched-source comparison between quantizers. No full50-step
quantized trajectory or decoded-video/task quality is evaluated.

## Reproduction

Original source revisions remain on `origin/dev`. Use existing pinned inputs,
checkpoint and native prompt. Fresh destinations and explicit process/disk
guards are required. No command downloads a model.

```sh
.venv/bin/python scripts/probe_cuda_affine_receiver.py \
    --receiver results/high-fifo-real-receiver-20261207/report.json \
    --native-parent results/ltx-portable-native-projections-v2-20261202 \
    --output results/fresh-cuda-affine-receiver
.venv/bin/python scripts/replay_ltx_native_step.py \
    --parent results/ltx-portable-native-projections-v2-20261202 \
    --prompt results/ltx-portable-native-prompt-20261202 --step 21 \
    --cuda-receiver results/fresh-cuda-affine-receiver/report.json \
    --projection-modes w8 a8w8 a9w8 \
    --output results/fresh-ltx-affine-step
```

A successful CUDA gate with unchanged backend/encoder hashes is required for
interventions. The archived original gate remains the actual parent of the
measured full-step run; the later independent final-A8 check strengthens its
validation without changing backend arithmetic.

## Resources

[Resources](resources.json) and actual [logs](logs/) preserve both gate runs,
the complete step study and20 passing focused tests. Runs use3GiB/no swap,
two CPUs, half the GPU allocator and a live4GiB Windows-host disk guard.
The complete study streams103,421,681,920 parameter bytes across four passes;
this is read/load volume, **not additional disk usage**. Peak resident parameter
bytes remain843,350,272. GPU peak allocated/reserved bytes are
1,151,584,768/1,243,611,136; host process high-water mark is1,758,192KiB.
Cgroup page-cache pressure reaches the3GiB cap with974,479 max events and zero
OOM/kills. Both small receiver gates remain below their cap. CUDA wall time
is not chip timing or evidence of hardware energy reduction.
