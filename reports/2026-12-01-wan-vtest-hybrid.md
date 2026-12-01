# Four/five/direct hybrid with unchanged precision: vtest

Three complete Wan2.2 VAE replays retain the old headroom selector's codes,
exponents and precision decisions. Selected four-product rows execute the
old path. Only its original A8 fallback rows use the guarded five-product
identity or direct code reuse. No comparison GEMM chooses a mode.

| Allowed source minimum, W7 | PSNR vs native BF16, dB | Issued partial vectors | Reduction vs matched A8 direct reuse |
|---|---:|---:|---:|
| auto6-w7 | 42.810055 | 102,064,174 | 18.672% |
| auto7-w7 | 44.189237 | 107,424,224 | 14.401% |
| auto8-w7 | 45.214077 | 116,912,479 | 6.840% |

All three complete raw/image arrays match the original A8/auto7/auto6
outputs byte for byte. Auto7/6 also retain every recorded aggregate
precision counter while issuing no more vectors on any native call.
Individual full controller masks are not archived. The audit checks270
call ledgers and six complete-array contrasts per clip.

Legacy `8-direct` precision counts describe the original selector fallback;
actual algorithm counts distinguish four, five and direct execution. An A8
fallback can now execute five products. Source range observation is shared
across candidate widths and N windows; this run still reads BF16 lowered
sources rather than an encoded producer cache. Representation conversion
and source-range costs must be included in a hardware comparison.

The current oracle stores eight weight planes: three originals, four full
F2 planes and one two-tap sum, sharing original code storage. Endpoint
aliasing could reduce this to six unique matrices, but is not implemented.
Extra weight traffic, source transforms, guards, output fan-out and setup
can remove the conditional work gain. Native BF16 quality is separate;
unchanged approximate outputs do not establish perceptual video quality.

[Evidence](statistics/2026-12-01-wan-vtest-hybrid), [cases](2026-12-01-wan-vtest-hybrid-cases.csv),
[byte contrasts](2026-12-01-wan-vtest-hybrid-contrasts.csv), [call ledgers](2026-12-01-wan-vtest-hybrid-layers.csv),
[audit](2026-12-01-wan-vtest-hybrid-summary.json). Every indexed object was freshly restored
and hash-checked. Source2e04febe is retained by remote snapshot
`snapshot/wan-hybrid-product-video-2026-12-01`.

```sh
.venv/bin/python scripts/report_temporal_paths.py \
    --archive reports/statistics/2026-12-01-wan-vtest-hybrid \
    --reference-archive reports/statistics/2026-12-01-wan-vtest-producer-source-tap-raw \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --output results/2026-12-01-wan-vtest-hybrid-recheck
```

Counts describe proposed INT8 K256/N128, distinct from existing FP8. Fixed
four-frame precision decision scope is unchanged. No CUDA time is treated
as target cycles or energy; long-step generation has a small decoder-only
MAC scope and must not inherit these local percentages as pipeline gains.
