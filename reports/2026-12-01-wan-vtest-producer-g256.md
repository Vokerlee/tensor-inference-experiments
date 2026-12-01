# Producer normalization aligned to physical K: vtest

Six complete Wan2.2 VAE replays repeat the early-source controls with channel
cells gcd(256,C). Main layers with C divisible256 now align source cells to
tap-major physical K256 blocks. The48-channel input retains16-channel cells;
its mixed-pixel receiver blocks still require regrouping. All comparisons
use the same tap-major weights and raw-source reference.

| Receiving policy, W7 | Producer representation | PSNR vs native, dB | Partial vectors | Aggregate source payload, B |
|---|---|---:|---:|---:|
| a8-w7 | cells8 | 45.017155 | 125,167,696 | 866,533,470 |
| auto6-w7 | cells8 | 42.152509 | 104,948,171 | 866,533,470 |
| auto7-w7 | cells8 | 43.664431 | 111,341,661 | 866,533,470 |
| a8-w7 | continuation9 | 45.214077 | 125,166,502 | 974,217,654 |
| auto6-w7 | continuation9 | 42.810055 | 104,947,344 | 974,217,654 |
| auto7-w7 | continuation9 | 44.189237 | 111,316,836 | 974,217,654 |

Each continuation case reproduces its matched raw-source complete raw/image
arrays byte for byte and matches all90 aggregate precision/path counters.
Individual complete controller masks were not archived. Native BF16 quality
is a separate comparator; these reconstruction metrics are not FID or
semantic video quality.

## Stronger format baseline

For C divisible256, continuation uses9.046875bits/value including globally
packed12-bit headers, versus8.046875 for plain codes. Both observe the same
861,473,472 supplied source values per complete replay. Larger cells reduce
header metadata; they do not reduce that value-observation count. The
48-channel input has a different metadata ratio, recorded per call.

An ordinary fixed-A8 producer cell aligned with a receiver K block can be
reused exactly without continuation. The extra bit is therefore a premium
for changing the receiving grid later, not a requirement for ordinary A8
reuse. Whole-network plain-A8 identity is not assumed: the input layer has
fragmented cells and subsequent activations can differ. A mixed exact-input
format is a useful stronger baseline.

Compared with the32-channel source controls, continuation retains identical
late-source outputs while reducing metadata. Plain sources change future
rounding and must be evaluated using actual complete outputs. Source9 and
fixed A8 also trade different matrix work against storage: source9 is not
a memory saving over plain source8. Any joint energy argument must include
that premium, recoding, selected transforms and additional weight handling.

## Reproducible evidence

[Six reports and12 output/log attachments](statistics/2026-12-01-wan-vtest-producer-g256),
[matched references](statistics/2026-12-01-wan-vtest-producer-source-tap-raw), [cases](2026-12-01-wan-vtest-producer-g256-cases.csv),
[array contrasts](2026-12-01-wan-vtest-producer-g256-contrasts.csv), [540 call ledgers](2026-12-01-wan-vtest-producer-g256-layers.csv),
[audit](2026-12-01-wan-vtest-producer-g256-summary.json). All archive objects were freshly restored and
hash-checked. Numerical source cdb493fd is retained by remote snapshot
`snapshot/wan-producer-normalization-controls-2026-12-01`.

```sh
.venv/bin/python scripts/report_source_codec.py \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --reference-archive reports/statistics/2026-12-01-wan-vtest-producer-source-tap-raw \
    --archive reports/statistics/2026-12-01-wan-vtest-producer-g256 \
    --output results/vtest-producer-g256-recheck
```

Payload describes one padded supplied native-call source, not a persistent
graph cache or measured traffic. Raw BF16 vector/skip users remain in the
Torch reference. Proposed INT8 K256/N128 differs from the existing FP8 mode.
No CUDA timing is interpreted as hardware cycles or energy.
