# Static operator boundaries in the installed model implementations

Source inspection, 11 December 2026. **No model was instantiated, no tensor
values or weights were loaded, and no new shape or quality measurement ran.**
The inspected installation contains `timm==1.0.22` and `diffusers==0.35.2`.
[File identities](statistics/2026-12-11-static-operator-scope/source-files.json)
record the actual installed files; version labels alone do not prove identity
with an upstream release or a previous experimental environment.

## The quantization location determines the operator

An affine-Q/K score calculation assumes no nonlinear operation between the
projections and their score product. A local affine–activation calculation
has a different scope. Neither property certifies a complete attention block,
FFN, model output or hardware execution.

| Model / source path | Observed boundary | Consequence for a local test |
|---|---|---|
| DINOv3 ViT-S, `timm.models.eva` | `vit_small_patch16_dinov3` uses the EVA path, fused QKV defaults, no Q/K normalization enabled on the inspected constructor path; Q/K RoPE follows the projections | Candidate for a shared-input affine-Q/K calculation, subject to runtime configuration, masks, actual code reuse and positional arithmetic. Do not substitute the separate Transformers implementation. |
| LTX-Video, `transformer_ltx.py` | Both Q and K pass through RMSNorm before attention. Default FFN activation is `gelu-approximate` | Affine-Q/K calculations stop at the normalization. The FFN's first projection plus activation is a separate local candidate. |
| Wan2.2, `transformer_wan.py` | The inspected `WanAttention` constructs Q/K RMSNorm, and the processor applies it. FFN selects `gelu-approximate` | Same normalization restriction; the first FFN projection/activation is available as a distinct boundary. |
| SANA, `sana_transformer.py` | Inverted 1×1 projection → SiLU on both halves → depthwise 3×3 → split → value × SiLU(gate) → pointwise projection, then optional norm/residual | There are TWO SiLU locations. A source after the first SiLU and before depthwise convolution defines an affine–SiLU–product local block; quantizing before the inverted projection does not. |

For `diffusers==0.35.2`, `FeedForward(..., activation_fn="gelu-approximate")`
selects the `GELU` wrapper with `approximate="tanh"`. Its `forward` executes
the linear projection before GELU. This is not the separately named
`geglu-approximate` or `ApproximateGELU` path. Any numerical activation contract
must name the actual approximation and its implementation error.

SANA self-attention uses `SanaLinearAttnProcessor2_0`, which applies ReLU to
Q and K before its context/readout products. Its cross-attention uses another
processor. Consequently an affine self-score argument must not be assigned
to all SANA attention operations by architecture name.

## Scope and strong existing controls

The DINO record's pinned constructor is selected through
[`modern_models.py`](../scripts/modern_models.py), which reads the checkpoint
configuration and does not inject a Q/K-normalization override. This inspection
does not replace checking the concrete instantiated module when a future run
is possible. The per-model cards retain checkpoint and historical-run scope.

LTX already has a [current-source mean-correction study](2026-12-07-current-mean-bypass.md)
covering all twelve saved projection inputs and complete-step controls. Its
favorable and unfavorable cases are established controls, not new discoveries.
A new receiving-error observer must compare against those preserved variants
and their exact source/weight arithmetic, rather than only uncorrected rounding.

SANA's depthwise stage is a useful local algebraic case, but it does not by
itself establish a significant energy target. The
[whole-GLUMBConv residency study](2026-12-09-glu-storage-residency.md) retains the
larger-block storage and traffic context. Residual windows, halos, coefficient
delivery and source placement remain paid even when the local equation fits.

All statements above are **static source observations**. They establish no
activation distribution, reference-error bound, corrected-code coverage,
task quality, compute-bound classification, target latency or energy result.

## Rechecking the observation

Read `EvaAttention`, `EvaBlock` and `vit_small_patch16_dinov3` in `eva.py`;
`LTXVideoAttnProcessor`, `LTXAttention` and `LTXVideoTransformerBlock` in
`transformer_ltx.py`; `WanAttention`, `WanAttnProcessor` and `WanTransformerBlock`
in `transformer_wan.py`; `GLUMBConv` and `SanaTransformerBlock` in
`sana_transformer.py`; and the named FeedForward/activation/linear-attention
classes. Compare file hashes before carrying these observations into a new
environment. Constructor overrides and checkpoint changes require rechecking.
