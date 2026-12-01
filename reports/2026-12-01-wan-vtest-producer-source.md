# Early packed producer source: vtest

Six complete Wan2.2 VAE replays on the recorded nine-frame clip: byte-only
and rounding-continuation sources, each with A8, dynamic A8/A7, or dynamic
A8/A7/A6 receiving policies and W7. Three matched raw-BF16 late-source
controls reuse one observed maximum across candidate widths. All cases use
the same tap-major K order, zero-aware products and prepared-weight policy.
Changing K order also changes weight quantizer groups; older channel-major
quality numbers are not a placement-only comparison.

## Complete output controls

| Receiving policy | Producer representation | PSNR vs native, dB | Partial vectors |
|---|---|---:|---:|
| a8-w7 | cells8 | 44.778829 | 125,167,465 |
| auto6-w7 | cells8 | 42.230396 | 104,953,472 |
| auto7-w7 | cells8 | 43.578881 | 111,338,593 |
| a8-w7 | continuation9 | 45.214077 | 125,166,502 |
| auto6-w7 | continuation9 | 42.810055 | 104,947,344 |
| auto7-w7 | continuation9 | 44.189237 | 111,316,836 |

All three continuation cases reproduce their matched raw-source complete
raw and image arrays byte for byte. All90 per-call aggregate precision/path
counters also match; individual full decision masks were not archived. The
plain-byte controls preserve less information and are allowed to differ.
PSNR is measured against native BF16 reconstruction, not FID or semantic
video quality. No training or per-network activation calibration is used.

## Observation and representation

Each supplied padded native-call source is encoded before overlapping
spatial windows. Source maximum observation visits 861,473,472 values,
versus 9,084,469,248 for matched late-source windows with a shared maximum
across all candidate widths (10.5453 times as many). This
counts values, not instructions or energy. Early quantization reuse is known
from MicroQonv; this experiment tests preserving later rounding decisions.

Channel cells use gcd(32,C), hence16 channels at the48-channel input and32
in the larger layers. Codes are byte-packed, continuation is one actual bit
per value, and global range classes pack two12-bit headers in three bytes.
For C divisible32 this is9.375bits/value with continuation or8.375 without;
the48-channel input uses slightly more metadata. The independent layer
ledger records actual payload sizes, including odd final header pairs.

The stored representation cannot recover arbitrary BF16 activations for
vector or skip consumers. The Torch reference still keeps their raw tensors.
Source reuse is per supplied padded call, including supplied cache frames;
it does not establish a persistent compressed graph cache or eliminate
re-encoding across calls. Encoding, recoding, bank access, byte alignment,
continuation reads and prepared transform weights all require hardware cost
evaluation. Proposed INT8 K256/N128 is distinct from the existing FP8 mode.

## Reproducible evidence

[Raw-source references](statistics/2026-12-01-wan-vtest-producer-source-tap-raw),
[encoded-source cases](statistics/2026-12-01-wan-vtest-producer-source-producer),
[cases](2026-12-01-wan-vtest-producer-source-cases.csv), [array contrasts](2026-12-01-wan-vtest-producer-source-contrasts.csv),
[540 call ledgers](2026-12-01-wan-vtest-producer-source-layers.csv), [audit](2026-12-01-wan-vtest-producer-source-summary.json).
All nine reports and18 logical output/log attachments were freshly restored
and hash-checked. Original numerical source6891794d is retained by remote
snapshot `snapshot/wan-producer-encoding-2026-12-01`. Model checkpoint/input
hashes and native geometry are included in the references.

```sh
.venv/bin/python scripts/report_source_codec.py \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --reference-archive reports/statistics/2026-12-01-wan-vtest-producer-source-tap-raw \
    --archive reports/statistics/2026-12-01-wan-vtest-producer-source-producer \
    --output results/vtest-producer-recheck
```

Larger256-channel source cells and a matched tap-major direct-only A8
denominator are separate controls. No target-chip speed or energy follows
from CUDA timings, observer counts or stored-byte ratios in this dataset.
