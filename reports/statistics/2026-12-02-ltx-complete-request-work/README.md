# Complete LTX request work and matrix interfaces

Pinned LTX-Video 0.9.7-dev, revision
`2101082f5eb5540770a2df43747feadb6f69b889`; local configurations only. All
parameters are meta tensors. No numerical weights, GPU execution, downloads,
model quality or target energy are measured. Every component's independent
Torch dispatch FLOPs agree with twice its recorded matrix/convolution MACs.

## Scope matters

The installed pipeline defaults to 50 steps, guidance 3 and 128 prompt tokens.
Classifier-free guidance doubles the denoiser batch; the cold request also
encodes a positive and negative prompt. Decoder work includes the conditioning
projections, which add 24,379,392 MACs beyond the native convolution-only counts.

| Video geometry | Decoder MACs | Denoiser MACs per call, CFG batch 2 | Decoder share, 50 calls and cold prompts |
|---|---:|---:|---:|
| 9×128×128 | 105,852,960,768 | 1,146,791,919,616 | 0.180522% |
| 9×256×256 | 423,338,704,896 | 3,333,400,035,328 | 0.251560% |
| 161×512×704 | 36,623,848,046,592 | 210,831,792,930,816 | 0.346181% |

One 128-token T5 prompt contributes 595,926,712,320 MACs. The instantiated
transformer has 13,042,569,344 parameters; hypothetical BF16 parameter bytes
are not compulsory reads or simultaneous target residency. The VAE parameter
inventory includes its unused encoder, while the executed work includes only
decoding. Native captures are [separately preserved](../2026-12-02-ltx-native-convolution-captures).

These are **dense MAC shares**, not energy shares or proof of compute-bound
execution. A decoder-only vector reduction cannot be applied to the complete
request. The separate [SANA-Sprint profile](../../../models/sana-sprint-06b/README.md)
has a different balance at its explicitly stated two-step settings; one
model's component shares do not transfer to another.

## Evidence and verification

Six geometry/guidance scopes retain 1, 2, 4, 8 and 50-step scenarios with both
cold and cached prompts: 60 request totals/fractions. Cached prompts skip only
text encoding; denoiser cross-attention projections remain included. Short-step
scenarios do not establish valid distilled checkpoints or numerical quality.
Lookup/vector/nonlinear operations, scheduler, tokenization and physical memory
activity are excluded. Dense masks do not establish sparse-kernel work elision.

All 3,150 linear projection records retain M/K/N, MACs and hypothetical BF16/FP8
fixed-width interface capacities. M remains an arbitrary streamed row count.
These capacities are not physical transfers or a validated quantization choice.
The report also retains all convolution call geometry, component output shapes,
configurations, installed core source, software and committed import identities.

A NumPy/stdlib auditor independently derives projection/interface work,
convolution geometry and MACs, T5 eager attention and LTX self/cross attention,
installed pipeline defaults and complete request totals. It does not import
Torch or the producer. Model parameter counts and numerical execution remain
inherited. All six audits pass after fresh restoration. Regression receipts
show exact agreement with every original pilot component/cold request and all
45 actual native convolution identities/shapes/work at both 128px and 256px.

## Reproduction

Use the existing pinned `requirements-modern-models.txt`. Config/source/log
attachments and all report statistics are preserved; weights are unnecessary.
Original source commits remain reachable:

- `snapshot/ltx-request-profile-2026-12-02`: `8d7b2c6b`.
- `snapshot/ltx-request-audit-2026-12-02`: `452641b7`.

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-02-ltx-complete-request-work \
    --restore results/ltx-request-restored
python scripts/audit_ltx_pipeline.py \
    --campaign results/ltx-request-restored/ltx-full-request-shapes-20261202 \
    --output results/ltx-request-restored-audit
```

To regenerate meta profiles, use the restored
`ltx-full-request-shapes-20261202/configuration` directory as `--checkpoint`;
it contains all three exact pinned configurations. No download is needed.
See [component/request profiling](../../../docs/ltx-pipeline-profile.md).
Both producer and auditor require a clean committed source checkout.
Archive verification establishes file integrity separately from arithmetic
checks; neither establishes physical inference behavior.
