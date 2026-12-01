# Independent real-video replay of temporal precision controls

This repeats the [development comparison](2026-12-01-wan-weight-controls.md)
on a different public video, with unchanged policy parameters and weights.
The input is OpenCV4.12.0 `samples/data/vtest.avi`, frames120–128, enlarged
bicubically while preserving aspect ratio and center-cropped to256×256.
The nine RGB frames are encoded by the pinned Wan2.2 VAE using posterior
mode; every decoder output is preserved. This is a held-out numerical witness,
not a representative video-quality benchmark or a generative-model evaluation.

Original video SHA256:
`45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf`.
Raw RGB SHA256:
`3a342b92103d4bd1758c93b3af01ede7734e4e251c316576206e95766cebfce1`.
Exact ffmpeg command/version, media bytes, RGB, latent and native output are
in the [baseline archive](statistics/2026-12-01-wan-heldout-baselines).
Source: [OpenCV pinned input](https://github.com/opencv/opencv/blob/4.12.0/samples/data/vtest.avi).

## Complete-video results

All modified cases use prepared W7, proposed INT8 K256/N128 products and the
same90 dense3×3×3 decoder calls. The100 native convolution call shapes and
cache geometry match the development capture. Original native reconstruction
has30.480408dB PSNR against the input RGB. Source precision decisions and
path selection are different interventions; matched direct controls retain
the SAME precision decisions before forcing direct products.

| Source policy | PSNR vs native, dB | PSNR vs RGB, dB | Partial vectors |
|---|---:|---:|---:|
| A8 direct | 45.074908 | 30.392140 | 128,311,296 |
| Uniform A8 auto | 45.074908 | 30.392140 | 127,966,737 |
| Uniform A7 auto | 41.361578 | 30.137801 | 114,129,748 |
| A7 paired / A8 singleton | 43.186358 | 30.254931 | 114,125,013 |
| Prepared-weight-only A7 | 43.953630 | 30.304829 | 114,113,230 |
| Live A8/7 | 44.362814 | 30.326548 | 114,099,833 |
| Uniform A6 auto | 36.317118 | 29.640946 | 108,128,645 |
| A6 paired / A8 singleton | 39.807207 | 30.057898 | 108,119,671 |
| Prepared-weight-only A6 | 41.665410 | 30.222166 | 108,115,505 |
| Live A8/7/6 | 43.343314 | 30.290567 | 108,112,107 |

Live selection adds0.4092/1.6779dB versus the weight-only7/6 controls, at
nearly matched partial-vector counts. Dynamic7/6 has11.0758%/15.7423% fewer
vectors than A8 direct. The incremental RGB reconstruction loss versus A8
is0.0656/0.1016dB. These different denominators must not be conflated.
Both dynamic outputs and uniform A8 are byte-identical to their respective
matched direct raw/image outputs. The experiment does not identify a causal
contribution from each individual local decision.

## Evidence and checks

[Cases](2026-12-01-wan-heldout-cases.csv),
[exact contrasts](2026-12-01-wan-heldout-contrasts.csv),
[audit summary](2026-12-01-wan-heldout-audit.json),
[RGB and temporal diagnostics](2026-12-01-wan-heldout-quality.csv),
[per-frame diagnostics](2026-12-01-wan-heldout-frames.csv) and
[full metrics](2026-12-01-wan-heldout-metrics.json).
The [policy archive](statistics/2026-12-01-wan-heldout-policies) plus baseline
archive contains ten complete reports and58 logical attachments. Fresh
restoration/hash verification succeeded. Source snapshot
`snapshot/wan-heldout-comparators-2026-12-01` retains the exact numerical code.

```sh
.venv/bin/python scripts/report_headroom_temporal.py \
    --baseline-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --archive reports/statistics/2026-12-01-wan-heldout-policies \
    --output results/wan-heldout-recheck
.venv/bin/python scripts/report_video_quality.py \
    --archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --archive reports/statistics/2026-12-01-wan-heldout-policies \
    --output results/wan-heldout-rgb-recheck
```

The independent audit recalculates both new and uniform full-output metrics,
source hashes, BF16 image conversion, scope, precision and candidate-work
counters, and six exact array contrasts. It does not regenerate all live
intermediate decisions. Temporal first-difference RMSE is not perceptual
flicker. No FID/CLIP, hardware throughput or energy claim follows. Candidate
encoding, transformed-weight residency, compaction, ports and output traffic
still need a realizable cost model. INT6/7 occupy byte containers; existing
FP8 and BF16 modes are separate baselines. No offline activation calibration
or new model-weight download was used.
