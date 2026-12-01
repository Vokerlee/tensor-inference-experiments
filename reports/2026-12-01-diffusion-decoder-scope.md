# Decoder gains require a denoiser-plus-decoder denominator

Shape-only execution of pinned Wan2.2 TI2V5B and SANA-Sprint0.6B architectures
counts a complete denoiser call and a complete VAE decode. Module convolution
hooks, explicit matrix dispatch and SDPA shape counts are independently
cross-checked against Torch's total dispatch FLOPs in a second execution.
No checkpoint weights are loaded. Each denoiser includes patch projection,
conditioning projections, attention and feedforward work.

The denominator below is steps × guidance branches × denoiser MAC plus
decoder MAC. It excludes text/image encoders, scheduler and vector work;
it must not be called a complete energy or latency denominator. Missing
positive-cost stages can only reduce the decoder's share of total work.

| Model | Decoded geometry | Steps | Guidance branches | Decoder MAC fraction | Ideal fixed text-K/V reuse MAC saving |
|---|---|---:|---:|---:|---:|
| wan22-ti2v | 9×256×256 | 2 | 1 | 70.593% | 3.675% |
| wan22-ti2v | 9×256×256 | 4 | 1 | 54.551% | 8.520% |
| wan22-ti2v | 9×256×256 | 50 | 1 | 8.761% | 22.349% |
| wan22-ti2v | 9×256×256 | 50 | 2 | 4.581% | 23.373% |
| sana-sprint | 1024×1024 | 2 | 1 | 78.863% | 0.420% |
| sana-sprint | 1024×1024 | 4 | 1 | 65.102% | 1.041% |
| sana-sprint | 1024×1024 | 50 | 1 | 12.986% | 3.390% |
| sana-sprint | 1024×1024 | 50 | 2 | 6.944% | 3.626% |
| sana-sprint | 256×256 | 2 | 1 | 69.613% | 5.935% |
| sana-sprint | 256×256 | 4 | 1 | 53.389% | 13.655% |
| sana-sprint | 256×256 | 50 | 1 | 8.394% | 35.066% |
| sana-sprint | 256×256 | 50 | 2 | 4.381% | 36.602% |

## Implication for target selection

At50 steps and two guidance branches, Wan's decoder is only4.581% of the
modeled MAC sum. A14.9% reduction in one decoder's array transactions is
therefore not evidence of a large whole-generation benefit. At SANA-Sprint's
installed default two steps with one embedded-guidance branch, the1024-square
decoder occupies78.863% of the modeled MAC sum. Few-step image synthesis
and standalone image/video reconstruction are stronger targets for a
decoder optimization than assuming all diffusion inference has this scope.

Step/branch rows are arithmetic scenarios: using a checkpoint at an arbitrary
low step count is not validated by these shape profiles. In particular,
Wan's two/four-step rows do not establish that its ordinary checkpoint gives
valid few-step samples. SANA-Sprint's default was inspected in the pinned
installed pipeline; no generated quality result is established here.

## Exact conditioning reuse is already a baseline

Wan text K/V projections cost289.910G MAC per denoiser call, versus a complete
1.159884T MAC call for the supplied9-frame256-square latent and512 text
positions. Those fixed projections could be computed once per guidance
branch, saving repeated projection work; their first construction is charged
in every row. This is existing exact conditioning reuse, distinct from
approximately reusing changing attention outputs. No new cache method is
claimed.

The raw Wan K/V payload is180MiB in BF16,90MiB in INT8,101.25MiB with nine
data bits, or45MiB at four bits PER branch, before metadata or other live
state. Two guidance branches double it. Thus the user's64MiB on-chip memory
does not make full exact/high-precision retention free. A four-bit payload
size alone says nothing about acceptable network quality.

SANA's300-position text K/V payload is36.914MiB BF16 per branch, independent
of the tested image geometry. Its relative projection work grows for smaller
images; selecting a different resolution can change which optimization is
worth investigating. Cache placement, quantization and other live tensors
need explicit accounting. No chip energy fraction follows from MACs.

## Reproduction

[All three profiles, per-layer shapes,36 scenarios, CSVs and logs](statistics/2026-12-01-diffusion-decoder-scope).
Three complete report objects and six CSV/log attachments were freshly
restored and hash-checked. Clean numerical source5ec58414 is retained by
`snapshot/diffusion-scope-2026-12-01`. Configurations are identified by pinned
checkpoint revisions and hashes; installed transformer-source hashes and
software versions are recorded. Weights remain unloaded.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python scripts/profile_diffusion_scope.py \
    --model wan22-ti2v --output results/wan-scope-recheck
HF_HUB_OFFLINE=1 .venv/bin/python scripts/profile_diffusion_scope.py \
    --model sana-sprint --output results/sana-1024-scope-recheck
HF_HUB_OFFLINE=1 .venv/bin/python scripts/profile_diffusion_scope.py \
    --model sana-sprint --latent-shape 1 32 8 8 --output results/sana-256-scope-recheck
```
