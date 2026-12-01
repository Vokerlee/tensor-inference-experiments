# Actual causal-video temporal integer controls


K256/N128 INT8 here is a proposed numerical/ISA mode, distinct from the
existing FP8 interface; no INT8 chip implementation is established by this replay.
Cached Wan2.2 TI2V5B VAE, pinned revision
`b8fff7315c768468a5333511427288870b2e9635`. A real Chromium media-test clip
is resized to256x256; nine RGB frames are encoded to the posterior mode
`[1,48,3,16,16]`, then decoded. This is one feasibility clip, not a
representative independent video-quality benchmark. Exact clip bytes,
RGB input, native latent/output, installed VAE source and hashes are preserved.
No random latent is substituted for encoded video.

## Native geometry and real changed outputs

The unchanged capture records100 Conv3d calls. Ninety dense unit-stride
3x3x3 calls change in the integer trials. Existing native calls offer64
nonoverlapping two-output tiles, with source samples in38 calls. About82.01%
of the recorded dense Conv3d MAC count lies in these within-call paired
outputs. This denominator excludes non-convolution operations and the video
denoiser; it is not energy or full-generation latency.
All100 native Conv3d call shapes and MACs also match the independently
counted complete decoder profile. Paired candidates represent70.9983% of
that broader matrix/convolution denominator, which also includes attention
and other products; see [scope ledger](2026-12-01-wan-temporal-scope.json).

Source quantization uses the current frame/spatial-window/K256 maximum.
INT7 weights share a scale across the three temporal taps for each K/output
column. Integer Winograd is used only when alignment and transformed INT8
ranges are exact; otherwise the same encoded source uses direct products.
Singleton and odd native tails use direct products without future chunks.

| Source / weights | Full-video image PSNR, dB | Zero-aware direct vectors | Zero-aware auto vectors |
|---|---:|---:|---:|
| INT6 / INT7 | 38.922920 | 128,311,296 | 107,999,598 |
| INT7 / INT7 | 44.388282 | 128,311,296 | 114,234,837 |
| INT8 / INT7 | 47.989832 | 128,311,296 | 128,011,433 |

Every row covers the actual modified decoder, including feedback into later
layers. The guarded and forced-direct complete raw/image arrays match byte
for byte at each source precision. The zero-aware implementation actually
compacts active rows and skips zero products in the numerical reference.
A source prefix that needs three direct products does not take a four-product
fast path. INT6/7 values still occupy INT8 containers; no K512 is assumed.

Conditional partial-vector reductions are15.83%,10.97%, and0.23%. They are
NOT energy or latency reductions: transforms, encoding, compacted row queues,
weight copies/programming, scale metadata, output merging and banking remain
unpriced. Direct and transformed weights require three and four temporal
planes; retaining both can increase weight storage/load cost. Source encoding
here follows spatial lowering, so this does not demonstrate reduced traffic
from a persistently compressed shared producer/cache tensor.

## Evidence

[Cases](2026-12-01-wan-temporal-controls.csv),
[exact controls](2026-12-01-wan-temporal-controls-contrasts.csv), and
[full evidence](statistics/2026-12-01-wan-temporal-controls).
Five reports,76 logical attachments, nine full-video cases and12 exact-array
contrasts are preserved. Fresh restoration verified all attachment hashes.
The independent auditor checks all declared source hashes, native call
geometry, work-count bounds, BF16 image conversion, FP64 metrics and complete
byte equality. It does not regenerate every live guard decision from the
unarchived full intermediate activations. Bounded native spatial samples and
their INT6/7/8 guard masks are retained separately in the same archive.

```sh
.venv/bin/python scripts/report_wan_temporal.py \
    --archive reports/statistics/2026-12-01-wan-temporal-controls \
    --output results/wan-temporal-recheck
```

Source metadata binds the pinned checkpoint and original RGB/latent tensors;
weight files remain in the external reproducible model cache. Snapshot tags
retain original numerical commits despite squash-merged development PRs.
GPU execution duration is not target accelerator time or energy. A narrower
source range before INT8 Winograd is already prior art; these controls alone
are not a demonstrated new algorithm.
