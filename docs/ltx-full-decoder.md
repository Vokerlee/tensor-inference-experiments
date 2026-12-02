# Fixed encoded convolution in a complete LTX decoder

`ltx_encoded_decoder.py` replays the exact native latent of a pinned local
LTX-Video 0.9.7 capture. It first requires the unchanged decoder to reproduce
its captured output byte for byte, including zero signs. It then compares
complete decoder outputs with selected encoded convolution replacements.
There is no model download, encoder rerun or text/video generation.

The `original` case must be first. `spatial-sfc46` replaces eligible inner
stride-one dense 3×3×3 convolutions with single-output-frame spatial filtering.
`c256-hybrid` uses temporal F2 × spatial SFC46 for layers with 256 input channels
and spatial SFC46 elsewhere. This is a fixed shape-only comparison motivated
by a conditional cost study, not a dynamic accuracy/energy controller. No
per-network activation calibration is performed; activation scales use current
values. Fixed transformed weights are prepared lazily once per layer/context.

Parent temporal padding/state preparation remains intact. Only actual inner
Conv3d arguments are replaced. Complete output pairs use four actual source
frames. An odd last output frame uses three actual source frames and the spatial
path, without computing an artificial second output. Spatial tiles are padded
and cropped; their extra arithmetic remains charged. Both primary and tail
weight representations are counted, without assuming shared storage.

The reusable `convolution3d_mapper.py` limits patch batches. The encoded runtime
still materializes transformed inputs and all-plane products for each batch.
Reported buffer maxima describe individual Python/CUDA tensors and do not prove
that a hardware schedule fits the target memories. N128 output panels and
proposed INT8 K256 groups retain their existing contract; a Python patch count
is not an imposed physical M dimension. Conditional zero-gated counts do not
enable execution gating.

## Run

Use the existing pinned `requirements-modern-models.txt`, a local checkpoint
and strict engine build, and the inputs restored from the
[native capture capsule](../reports/statistics/2026-12-02-ltx-native-convolution-captures).

```sh
python scripts/ltx_encoded_decoder.py \
    --capture results/native-restored/ltx-bitchecked-native256-20261202 \
    --parent results/native-owned128 \
    --capture-audit results/native-restored/checks/bitchecked-audit-256.json \
    --checkpoint /path/to/local/pinned/snapshot \
    --library /path/to/local/engine-library.so \
    --tile-batch 64 \
    --output results/ltx-encoded-full256
```

The installed LTX source, local checkpoint identities, capture/audit/parent,
source commit/files, engine source/binary and software versions are recorded.
Every eligible convolution must retain its captured identity and input/output
shapes. A progress report preserves completed calls and preparations if a later
operation fails. Completed cases preserve FP32 views of actual raw BF16 outputs,
BF16-arithmetic image conversions and metrics against the native decoder.
Original case outputs are preserved before the byte-identity check, so a failed
reference check can be investigated. Context exit restores original module
methods, including an existing instance override.

Pixel fidelity on a reconstructed media-test clip is a whole-decoder numerical
check. It is not representative generative-task quality or evidence of target
latency, physical traffic, energy or an original filtering algorithm. CUDA
allocation and execution are distinct from target hardware behavior.

## Independent evidence audit

The NumPy/stdlib auditor recomputes output metrics, BF16 storage/image views,
layer geometry, all temporal/spatial tail counts, dense integer issue counts
and individual tensor-payload maxima. Prepared code/scale identities must match
the separately independently replayed local encoded controls. Conditional zero
counts are checked against the dense bound; their actual flags and complete
network arithmetic are inherited rather than independently regenerated.

```sh
python scripts/audit_ltx_encoded_decoder.py \
    --campaign results/ltx-encoded-full256 \
    --capture results/native-restored/ltx-bitchecked-native256-20261202 \
    --parent results/native-owned128 \
    --encoded-controls results/encoded-restored/ltx-encoded-controls-compact-20261202 \
    --encoded-audit results/encoded-restored/ltx-encoded-controls-compact-audit-20261202/report.json \
    --output results/ltx-encoded-full256-audit
```

The audit also measures reconstruction fidelity against the resized source RGB
frames, using FP64 uint8/255 normalization. This differs from numerical fidelity
to the native decoder output. Both errors, their squared differences and their
inner-product cross term are retained, including per-frame source-RGB scores.
A smaller discrepancy from the native implementation need not improve source
reconstruction by the same amount. Frames of one clip are not independent
validation media; neither measurement establishes generative-model task quality.
