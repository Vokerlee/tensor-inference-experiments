# Live precision and temporal path co-selection

Same pinned Wan2.2 VAE, nine-frame encoded real-video capture and prepared
INT7 temporal weights as the [fixed-precision controls](2026-12-01-wan-temporal-controls.md).
No activation calibration or training. K256/N128 INT8 is a proposed numerical
interface distinct from the existing FP8 mode, not a measured chip mode.

## Executed rule

For each current four-frame spatial-window/K group, form INT8 and INT7
codes; optionally also INT6. For each physical output-column window, retain
the highest precision whose aligned temporal transform fits INT8, whose
prepared weights are representable, and whose nonzero product count beats
INT8 direct computation. If none qualifies, keep the INT8 source and direct
path. Singleton native outputs always keep INT8. Selection uses source range,
rounding, shifts, additions and activity checks; no receiving GEMM chooses it.

This selects one actual product path; candidate encodings are additional
work. The reference repeats maxima/source guards and retains candidates.
It is not an optimized hardware pipeline. Source quantization remains after
spatial lowering and does not demonstrate a globally compressed producer cache.
Precision decisions are lossy; exact lowering guarantees only the same output
as direct multiplication of the SELECTED codes. The forced-direct control
therefore retains those decisions and changes only the multiplication path.

## Full-network outcomes on this one development clip

| Source policy, all W7 | Image PSNR vs native, dB | Partial vectors |
|---|---:|---:|
| All A8, zero-aware direct | 47.989832 | 128,311,296 |
| All A7, zero-aware auto | 44.388282 | 114,234,837 |
| A7 paired / A8 singleton, shape-only | 46.398801 | 114,229,954 |
| Live A8/A7 co-selection | 47.510004 | 114,222,573 |
| All A6, zero-aware auto | 38.922920 | 107,999,598 |
| A6 paired / A8 singleton, shape-only | 42.620479 | 107,989,382 |
| Live A8/A7/A6 co-selection | 46.378611 | 107,989,650 |

The dynamic seven-bit-floor rule improves1.11dB over the causal shape-only
control at similar conditional work, rather than attributing the entire
3.12dB gain over uniform A7 to runtime eligibility. The six-bit-floor rule
improves3.76dB over its shape-only control. These are whole-decoder
counterfactual observations; they do not prove additive local error causes,
population/task quality, or energy savings. The [prepared-weight-only comparator](2026-12-01-wan-weight-controls.md)
and [an independent clip](2026-12-01-wan-heldout-controls.md) provide stronger
controls; broad task quality and hardware costs remain unverified.

Both dynamic complete raw/image outputs match their selected-direct controls
byte for byte. The number of partial vectors is10.98%/15.84% below all-INT8
direct on this workload. Extra encoders, transform/range checks, queues,
weight copies, memory/port traffic, inverse work and ISA changes are unpriced.
Do not interpret the count reduction as chip speed or energy. Dynamic source
precision plus a known transform is not alone an established novelty claim.

## Preserved evidence and checks

[Comparison cases](2026-12-01-wan-headroom-controls.csv),
[exact controls](2026-12-01-wan-headroom-controls-contrasts.csv), and
[statistics](statistics/2026-12-01-wan-headroom-controls).
Five new complete reports and11 byte-preserved logical attachments; all
freshly restored and hash-checked. The independent audit recalculates new
full-video metrics and BF16 conversion, verifies source commits, source
precision counters, native graph scope and candidate-work bookkeeping, and
checks four exact raw/image contrasts. Imported uniform rows retain the
[earlier independent audit](2026-12-01-wan-temporal-controls.md).
It does not independently reconstruct every live decision without full
intermediate activation tensors. The linked earlier archive supplies original
video/RGB/latent/native outputs and uniform comparator evidence.

```sh
.venv/bin/python scripts/report_headroom_temporal.py \
    --archive reports/statistics/2026-12-01-wan-headroom-controls \
    --baseline-archive reports/statistics/2026-12-01-wan-temporal-controls \
    --output results/wan-headroom-recheck
```

All comparisons use one reused resized clip. Independent generation/task
quality and a realizable memory/array schedule are separate validation gates.
