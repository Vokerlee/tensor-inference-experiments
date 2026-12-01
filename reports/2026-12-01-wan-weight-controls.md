# Prepared-weight precision control and original-video reconstruction

This strengthens the [live path/precision comparison](2026-12-01-wan-headroom-controls.md)
on the same nine-frame development clip and pinned Wan2.2 VAE. Weights remain
INT7, singleton native outputs INT8. The comparator chooses INT7 or INT6 for
paired sources using only prepared weight-transform eligibility, even if the
current source later requires direct multiplication. The dynamic rule instead
lowers precision only for a legal cheaper live transform. Neither is trained
or activation-calibrated. Candidate encoders and guards remain reference work.

| Paired-source policy | PSNR vs native, dB | Partial vectors |
|---|---:|---:|
| Weight-only INT7 | 47.064704 | 114,231,341 |
| Live INT8/7 | 47.510004 | 114,222,573 |
| Weight-only INT6 | 44.818945 | 107,991,406 |
| Live INT8/7/6 | 46.378611 | 107,989,650 |

The dynamic increment over this stronger static control is0.4453/1.5597dB,
smaller than the difference from uniform precision. Product counts are nearly
matched. Two short full-output comparisons do not attribute error additively
to individual guards or establish population quality.

## Fidelity to the original RGB input

A separate array audit uses original uint8 RGB divided by255 in FP64. The
native BF16 autoencoder reconstruction is36.327762dB. All-A8, dynamic7 and
dynamic6 reconstructions give36.145603,36.092271 and35.995359dB, respectively.
Thus dynamic7 adds0.0533dB reconstruction loss relative to all-A8 on this clip.
This is reconstruction PSNR, not generation FID, semantic accuracy or perceived
video quality. Temporal first-difference RMSE is a numerical diagnostic.

[Policy comparisons](2026-12-01-wan-weight-controls.csv),
[exact controls](2026-12-01-wan-weight-controls-contrasts.csv),
[full/video and temporal fidelity](2026-12-01-wan-original-rgb-quality.csv),
[per-frame fidelity](2026-12-01-wan-original-rgb-frames.csv), and
[full metrics](2026-12-01-wan-original-rgb-metrics.json) are preserved.
The [additional archive](statistics/2026-12-01-wan-weight-controls) contains
two complete reports and four output/log attachments; original clip, native
outputs and earlier cases remain in the two linked earlier archives.

## Reproduction and limits

```sh
.venv/bin/python scripts/report_headroom_temporal.py \
    --baseline-archive reports/statistics/2026-12-01-wan-temporal-controls \
    --archive reports/statistics/2026-12-01-wan-headroom-controls \
    --archive reports/statistics/2026-12-01-wan-weight-controls \
    --output results/wan-weight-recheck
.venv/bin/python scripts/report_video_quality.py \
    --archive reports/statistics/2026-12-01-wan-temporal-controls \
    --archive reports/statistics/2026-12-01-wan-headroom-controls \
    --archive reports/statistics/2026-12-01-wan-weight-controls \
    --output results/wan-rgb-recheck
```

All archive objects were freshly restored and hash-checked. The independent
audit verifies declared source commits, complete native graph scope, candidate
and precision counters, raw metrics, image conversion and six byte-identical
raw/image selected-direct or all-A8 contrasts. It does not regenerate every
intermediate live decision. The proposed INT8 K256/N128 interface differs
from existing FP8. No packed storage, SRAM/queue schedule, hardware cycles or
energy saving is demonstrated by these software vector counts.
