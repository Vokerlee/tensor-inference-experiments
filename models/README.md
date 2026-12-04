# Model knowledge base

Short per-model descriptions and preserved measurement evidence. Keep static
architecture/checkpoint facts separate from input-dependent statistics,
shape-only profiles, numerical quality, software-backend timing and hardware
estimates. An architecture name alone does not define a reproducible run.

| Model | Conditions / role | Card |
|---|---|---|
| DINOv3 ViT-S | 256×256 image, batch1 | [Card](dinov3-small/README.md) |
| ConvNeXt-V2 Tiny | 224×224 image, batch1 | [Card](convnextv2-tiny/README.md) |
| SANA-Sprint0.6B | 1024×1024 image, batch1;32×32 latent;300 text tokens | [Card](sana-sprint-06b/README.md) |
| DC-AE SANA decoder | 32×32×32 latent to1024×1024 RGB; decoder only | [Card](dc-ae-sana-decoder/README.md) |
| SDXL decoder |1024×1024 RGB; decoder only, shape profile | [Card](sdxl-decoder/README.md) |
| LTX-Video 0.9.7 transformer | sampled attention/FFN integer partials, steps 0/24/49; no new generation | [Card](ltx-video-097-transformer/README.md) |
| LTX-Video0.9.7 decoder |17 frames at256×256; shape profile | [Card](ltx-video-097-decoder/README.md) |
| Wan2.2 TI2V decoder |9 frames at256×256; chunked shape profile | [Card](wan22-ti2v-decoder/README.md) |
| ResNet18 | retained historical profile | [Card](resnet18/README.md) |
| ResNet50 | retained historical profile | [Card](resnet50/README.md) |
| ConvNeXt Tiny | retained historical profile | [Card](convnext-tiny/README.md) |
| MobileNet-V3 Large | retained historical profile | [Card](mobilenet-v3-large/README.md) |
| ViT-B/16 | retained historical profile | [Card](vit-b16/README.md) |
| Swin-T | retained historical profile | [Card](swin-t/README.md) |
| Stable Diffusion1.5 UNet | retained historical profile | [Card](sd15-unet/README.md) |
| DiT-XL/2,256px | retained historical denoiser profile | [Card](dit-xl2-256/README.md) |

Profiles are immutable records: add a new date/condition-specific filename
when input size, batch, precision, coverage or implementation changes. Keep
complete JSON/CSV statistics, source/checkpoint hashes and unfavorable results;
link report-level aggregates instead of replacing detailed evidence with a
single headline. Existing historical fields are preserved as originally
recorded, including missing provenance or dirty flags. Do not retrospectively
claim stronger provenance for an old run.

Large checkpoints and regenerable input materializations remain in ignored
results/cache paths with exact replay recipes and fingerprints. Preserve full
measured output/error arrays and controller tapes in indexed compressed archives
when they are needed to audit a result; rendered previews can be regenerated.
Keep both concise interpretations and the complete scientific evidence. PhD hypotheses and
private planning do not belong in model cards.

[Complete statistical archive](../reports/statistics/2026-11-23/README.md)
preserves all JSON scientific records available at the dated snapshot; its
[per-model index](../reports/statistics/2026-11-23/models.md) includes historical
and preliminary runs. [Archive conventions](../docs/statistics.md) specify
integrity checks, immutable snapshots and large-array handling.

[Extended complete statistics](../reports/statistics/2026-11-23-adaptive/README.md)
add19 full reports, including all window-level phase traces and an independent
1000-image ConvNeXt-V2 holdout. The SANA card now distinguishes denoiser-only
and complete cold-prompt request profiles; MAC shares are not energy shares.
