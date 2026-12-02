# Capturing executed 3D convolution regions

`convolution_regions.sample` separates deterministic sampling from a particular
model wrapper. It records actual Conv3d call geometry and mathematical MACs.
For dense stride-one/dilation-one 3×3×3 operations with numeric zero padding,
it captures complete output regions and their corresponding padded inputs.
The default output tile is 2×4×4, requiring a 4×6×6 input region.

The input must be the argument actually received by the inner convolution.
A parent's temporal padding, cache concatenation or other preparation is already
present. The sampler adds only the convolution module's declared padding.
It neither fabricates future frames nor infers causal behavior from a shape.

Region indices are evenly spaced in the complete output grid and rounded using
exact integer nearest-even arithmetic. Incomplete temporal/spatial tails and
unsupported calls remain explicit in the geometry; they are not silently
counted as accelerated or representative samples. Original native output regions
are saved alongside source patches and positions. Optional weight omission lets
a model wrapper bind unchanged weights to an earlier capture by hash.

BF16, FP16 and FP32 values are stored as lossless FP32 views of those formats.
FP64 arguments are rejected rather than silently truncated. Dense MACs describe
executed mathematical work, not physical array requests, memory transfers,
latency or energy. A small deterministic sample is not a task-quality dataset.

## Native LTX capture

`ltx_decoder_capture.py` reads an explicit local LTX-Video0.9.7-dev checkpoint,
checks its pinned configuration/weight hashes and runs native encode/decode.
It never downloads weights or media. Use the existing pinned dependencies in
`requirements-modern-models.txt`; no dependency versions are duplicated here.
The input directory follows `video_input.py`: `frames.rgb`, `source.json` and
the original hash-verified media container.

```sh
python scripts/ltx_decoder_capture.py \
    --checkpoint /path/to/2101082f5eb5540770a2df43747feadb6f69b889 \
    --input results/video-rgb \
    --frames 9 --source-height 256 --source-width 256 \
    --height 128 --width 128 --samples 8 \
    --output results/ltx-native-128
```

The producer requires clean committed sources, 8n+1 frames and spatial output
sizes divisible by32. It records source/software/checkpoint identities,
preprocessing, actual per-call geometry and sampled arrays, resized RGB,
posterior-mode latents and complete native decoder output. Hooks observe a
second decode, which must be byte-identical to the first. TF32 and reduced
precision BF16 reductions are disabled; the decoder timestep is zero.

The pinned decoder is noncausal; parent temporal padding remains part of its
actual execution. This is native numerical evidence, not an optimized model or
a complete text-to-video generation benchmark. Different resolutions of one
clip do not provide independent media coverage. Device/software pinning and
observed byte replay do not imply cross-device bit reproducibility.

To avoid duplicating unchanged weight arrays in a follow-up capture, pass
`--parent results/ltx-native-128`. The parent must directly own its weight arrays;
chains of inherited weights are rejected. Each weight/bias is checked against
the current module, and the parent report/attachments are hash-bound. The parent
remains required for later numerical experiments. Configurations, activations,
positions and native output are always retained in the new capture.

## Independent capture checks

`ltx_capture_data.py` loads arrays and directly owned/inherited weights with
strict attachment hashes, bounded paths, shape/dtype checks and parent identity.
It imports no Torch and is shared by numerical replay tools.

```sh
python scripts/audit_ltx_capture.py \
    --capture results/ltx-native-256 \
    --parent results/ltx-native-128 \
    --output results/ltx-native-256-audit
```

The auditor checks committed producer sources, original media/RGB identities,
attachment ownership, native BF16/FP16 views, sampling positions, padding,
complete-region/tail accounting and dense convolution MACs. It reconstructs
local convolutions in FP64 with a conservative FP32-accumulation/output-rounding
envelope. The envelope assumes finite accumulation and at most4K+8 rounding
steps for K scalar products; it does not certify vendor arithmetic bit for bit.
Preprocessing and whole native encode/decode remain inherited observations.
Only sampled regions receive this local numerical check. No task-quality or
physical timing/energy conclusion follows from a passing audit.

## Reconstructing an owned weight attachment set

`restore_ltx_capture_weights.py` reconstructs an earlier owned-weight capture
from a compact capture of the same regions, its original parent report and the
pinned local safetensors checkpoint. It reads CPU tensors directly; no model
forward or GPU is needed. This permits small evidence capsules to retain source
patches and native results without copying all fixed weight tensors into Git.

```sh
python scripts/restore_ltx_capture_weights.py \
    --compact results/ltx-native-128-compact \
    --parent-report /path/to/original-owned-report.json \
    --checkpoint /path/to/snapshot/vae/diffusion_pytorch_model.safetensors \
    --output results/ltx-native-128-owned
```

Every reconstructed weight array and entire original NPZ container must match
its declared SHA256. The original parent report is installed only after all
attachments, baseline and installed model source match. The compact capture
must contain the same sampled regions as that parent; a higher-resolution
follow-up is not an interchangeable substitute. Serialization differences cause
an explicit failure, retaining the partial reconstruction for inspection.
