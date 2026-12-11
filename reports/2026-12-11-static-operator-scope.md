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

## Normalization domains and sampled matrix panels

In the inspected LTX source, `LTXAttention` supports
`qk_norm="rms_norm_across_heads"`. It constructs Q/K `torch.nn.RMSNorm`
over `dim_head * heads` and `dim_head * kv_heads`, respectively, with
`eps=1e-5` and affine parameters enabled. The processor applies both norms
before `unflatten` divides the projection outputs into heads. These Q/K
parameters are separate from the block's `norm1`/`norm2` configuration.
This describes the hash-bound installed source, not a newly instantiated
checkpoint or measured affine-parameter values.

A physical N128 output panel is consequently not automatically one LTX
normalization domain. Likewise, the LTX cases in the
[receiver-witness screen](2026-12-10-receiver-witness-headroom.md) are sampled
attention-output and FFN-output projections; they are not Q/K projection
captures. `receiver_witness_inputs.py` and `pinned_receiver_inputs.py`
retain full K and the first 128 output rows of those weight matrices.

The portable receiver capsule stores reference energy and candidate-error
energy, but not candidate-output energy or paired full outputs. Those two
norms alone do not identify error after RMS normalization. Neither a full
normalization-domain metric nor a claim of attenuation can be reconstructed
by independently normalizing this panel. Learned affine gains, the actual
regularizer and finite normalization arithmetic add further requirements.
The saved error uses `(candidate - x) @ w.T`; a paired finite-output metric
must also distinguish this residual-product path from subtracting two
separately computed products.

Finally, LTX's residual stream remains an input to addition as well as later
normalization. A scale change invisible to an ideal normalized branch can
still affect an unnormalized consumer. Record the actual consumers and axes
before using a normalization invariant to select precision. These are scope
observations; no new model, activation or quality measurement was performed.

## Scope and strong existing controls

### A shared input is not necessarily three preparation sites

Follow-up source inspection distinguishes shared projection inputs from the
nonlinear operations *after* their outputs. Q/K normalization restricts an
affine score calculation; it does not prevent Q/K/V from sharing the source
before their projections.

| Inspected path | Shared source / projection boundary | Required comparison scope |
|---|---|---|
| DINO EVA fused-QKV branch | One `qkv` linear produces all three outputs before reshape/unbind | A per-linear preparation already sees the combined QKV weights. Three separately prepared conversions are an alternative, not the existing fused baseline. |
| LTX self-attention processor | `encoder_hidden_states=None` aliases the current hidden tensor for separate Q, K and V calls | Compare common preparation with separate preparation at this actual input. The inspected processor calls the separate linears; a generic fusion flag alone does not establish a fused execution path. |
| Wan self-attention helper | Unfused branch calls separate Q/K/V; fused branch calls `to_qkv(...).chunk(3)` | `WanAttention.fuse_projections` already concatenates weights and biases. Include this supported source path rather than crediting ordinary QKV fusion as new. |
| LTX/Wan cross-attention | Q consumes hidden states; K and V consume encoder states | The source-sharing group is K/V. Q is a different tensor and cannot be included merely because its dimensions match. Wan also provides a fused KV branch. |
| SANA self-attention | `SanaLinearAttnProcessor2_0` uses the same hidden tensor for separate Q/K/V calls | ReLU on Q/K occurs later. Common source preparation is a distinct question from affine score correction. The cross-attention processor instead shares encoder input between K/V. |
| SANA GLUMBConv expansion | One `conv_inverted` produces both content/gate halves before nonlinear and depthwise operations | A later `chunk` does not create two independently prepared expansion inputs. A linear-layer quantizer does not automatically implement convolution support. |

These are supported branches and constructor defaults, not observations of
which branch a historical model run executed. Shape matching alone establishes
neither tensor identity nor storage/code reuse. Group boundaries also depend on
the actual processor and any later model transformation.

Common preparation is already implemented in
[SmoothQuant](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py):
its helpers jointly rescale QKV, gate/up and one parallel attention/FFN case.
[Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/be1bfe5af2643c7746b826b0d705f4cd63c23b66/modelopt/torch/export/quant_utils.py)
also prepares common prescales and quantizer metadata for grouped consumers.
Neither source inspection proves a target-hardware conversion/traffic saving.

A future numerical comparison must retain native/fused operation, common
preparation, and independent preparation as separate controls, with the same
weight format and full receiving-block quality check. Charge actual source
reads, conversion work, metadata and lifetimes. Independent consumers do not
require simultaneous full encoded copies: a retained raw source with just-in-time
conversion is another legal control. No capacity gain follows from counting
copies that the competing schedule need not retain.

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
