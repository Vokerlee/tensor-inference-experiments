# Complete-decoder INT8 scale-format controls


K256/N128 INT8 here is a proposed numerical/ISA mode, distinct from the
existing FP8 interface; no INT8 chip implementation is established by this replay.
Four previously used captured SANA inputs; 24 eligible dense 3x3 decoder
convolutions. All changed products use INT8 codes, K256/N128 and the same
per-K accumulation/inverse convention. Source-storage quantization is disabled.
These are established scale baselines, not a new quantization algorithm.

| Tile | Activation/weight scale | Full image PSNR, dB | Conditional partial vectors, four inputs |
|---|---|---:|---:|
| F2 | Linear FP32 | 45.870838 | 249,692,160 |
| F2 | Three-fraction-bit dyadic | 45.652212 | 249,692,160 |
| F4 | Strict-containing POT | 32.700073 | 140,451,840 |
| F4 | Three-fraction-bit dyadic | 35.097741 | 140,451,840 |
| F4 | Linear FP32 | 35.629513 | 140,451,840 |

Finer scales improve F4 but do not recover F2 fidelity in these controls.
The dyadic format approaches linear-scale F2 quality. Neither observation
establishes generative task quality, general network behavior or device energy.
F4 uses fewer reference partial vectors; input/output transforms, metadata,
weight preparation, live tensors and buffering remain separate costs.

Scales contain the current maximum. Linear scale division and containment
checks use FP64 in the observer oracle. Logical scale metadata is counted as
16-bit POT exponents, 16-bit exponents plus three fraction bits for dyadic,
and 32-bit linear scales. These are explicit conditional formats, not minimum
encodings or a packed-memory implementation. All scale tensors are FP32.
The scalar epilogue applies activation and weight scales after each integer
partial; the integer dot is represented exactly by BF16 products/FP32 sums.

Do not equate the strict-POT result with historical controls using a rounded
FP32 log weight observer. Observer boundaries can change grids and subsequent
network trajectories. [VS-Quant](https://arxiv.org/abs/2102.04503) already supplies
non-POT scale and reciprocal-based implementation baselines.

## Evidence and regeneration

[Cases](2026-12-01-winograd-scale-formats.csv),
[per-input metrics](2026-12-01-winograd-scale-formats-inputs.csv), and
[byte-preserved statistics](statistics/2026-12-01-winograd-scale-formats).
The archive contains three original reports and 47 logical attachments,
including captured inputs, aggregate and durable single-input outputs, and logs.
All attachments were restored into a fresh temporary directory and hash-checked.
Source commits are reachable through the numerical snapshot tags.

The first F4 process ended with SIGTERM after completing POT/dyadic cases and
two linear inputs; its recorded running state and partial data remain unchanged.
The full linear comparison comes from a separate complete four-input replay.
The auditor excludes incomplete whole cases, checks all 8 complete cases and
32 per-input metric records, verifies native outputs against the original
capture, BF16 image conversion, individual/aggregate agreement, source hashes,
and per-layer K/N/metadata counts.

```sh
.venv/bin/python scripts/report_winograd_scales.py \
    --archive reports/statistics/2026-12-01-winograd-scale-formats \
    --output results/winograd-scale-recheck
```

GPU execution duration is not a hardware cycle/energy measurement. The
observations concern reused inputs and pixel fidelity, not independent FID,
video perceptual quality or a complete system energy budget.
