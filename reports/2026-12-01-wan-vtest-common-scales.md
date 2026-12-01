# Header-certified common temporal scales: vtest

Full pinned Wan2.2 VAE replay on the independent OpenCV vtest clip, nine256-square frames.
Use the [original precision controls](2026-12-01-wan-heldout-controls.md)
for input/checkpoint provenance and unchanged native graph scope. All90 eligible
dense3×3×3 calls change; native singleton outputs remain A8, weights W7.

## Rule and complete outputs

Start with four frame-local A8 groups. Magnitude/exponent headers determine
a common grid that bounds source codes by63 and two-term transform codes
by126. Prefer this path only with prepared weight eligibility, source-scale
spread at mostD and header-known selected-direct work above four products.
Otherwise keep original A8/direct. The selected multiplication path uses
actual modified codes; no receiving GEMM chooses it.

`commonD` uses a containing grid. `commonD-nearest` also permits the outer
half-step63.5, resolving it to legal code63, which avoids doubling the grid
step for an extreme code127. Both round already encoded A8 values, so these
are different from independently quantizing original BF16 to A7. The source
error bound concerns encoded-source envelopes, not network/task quality.

| Mode | PSNR vs native, dB | Partial vectors | Fewer vs A8 direct |
|---|---:|---:|---:|
| common0-w7 | 44.335172 | 120,165,452 | 6.3485% |
| common1-w7 | 43.414571 | 110,848,916 | 13.6094% |
| common2-w7 | 43.136727 | 107,832,284 | 15.9604% |
| common0-nearest-w7 | 44.354578 | 120,151,965 | 6.3590% |
| common1-nearest-w7 | 43.427635 | 110,831,183 | 13.6232% |
| common2-nearest-w7 | 43.159676 | 107,830,170 | 15.9621% |

Endpoint refinement has a small observed effect; it is a stronger numerical
control, not an established new quantization principle. ChangingD trades
fidelity for transform eligibility. These points must also be compared with
[dynamic and prepared-only precision controls](2026-12-01-wan-heldout-controls.md).
Matrix-vector work alone does not rank total controller/transform/memory cost.

## Implementation scope

The reference performs one BF16-to-A8 encoding, reduces magnitude headers,
recodes all paired source values once before N-window reuse and instruments
range assertions. It does not demonstrate a producer-supplied header, a
globally compressed activation cache or optimized physical compaction.
The deployed header certificate could avoid element-wise range selection;
its cost and required source-header availability remain separate gates.

K256/N128 INT8 is proposed and distinct from currentFP8. INT7 occupies byte
containers. Extra direct/transformed weights, mode switches, source/inverse
transforms, scalar stages, SRAM/bank traffic and output queues remain unpriced.
Counts are not CUDA-derived chip timing or energy. Two short videos do not
establish generation/perceptual task quality.

## Reproducible evidence

[Cases](2026-12-01-wan-vtest-common-scales-cases.csv), [exact controls](2026-12-01-wan-vtest-common-scales-contrasts.csv),
[audit](2026-12-01-wan-vtest-common-scales-summary.json), [original-RGB fidelity](2026-12-01-wan-vtest-common-scales-quality.csv),
[frame metrics](2026-12-01-wan-vtest-common-scales-frames.csv), [complete metrics](2026-12-01-wan-vtest-common-scales-metrics.json),
and [archive](statistics/2026-12-01-wan-vtest-common-scales). Eight complete reports and16 logical
output/log attachments, freshly restored and hash-checked. BothD1 boundary
modes are byte-identical to their matched selected-direct raw/image controls.
No intermediate header/decision tensor is independently regenerated.

```sh
.venv/bin/python scripts/report_common_scale_temporal.py \
    --baseline-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --archive reports/statistics/2026-12-01-wan-vtest-common-scales \
    --output results/vtest-common-recheck
```

Original numerical sources remain reachable through
`snapshot/wan-header-common-scale-2026-12-01` and
`snapshot/wan-continuation-cell-controls-2026-12-01`. The latter also contains
subsequent codec experiments; those are not used in these A8 common-scale runs.
