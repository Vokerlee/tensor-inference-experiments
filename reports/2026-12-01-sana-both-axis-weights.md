# Both one-axis layouts on real SANA weights

A clean CPU/meta screen uses pinned SANA-Sprint0.6B VAE weights and native
1024 output geometry. The25 dense unit-stride3x3 layers include final RGB.
Vertical and horizontal transforms are measured independently: square image
geometry does not make their prepared-weight eligibility interchangeable.

| Weight bits | Vertical full-F2 eligible K/N | Horizontal full-F2 eligible K/N | Five-product eligible, both axes |
|---:|---:|---:|---:|
| 8 | 1/385 | 1/385 | 1/385 |
| 7 | 75/385 | 69/385 | 385/385 |
| 6 | 385/385 | 385/385 | 385/385 |

W7 two-weight sums fit INT8 by construction; W6 three-weight sums do too.
For generic active products, unsplit im2col requires120,471,552 vectors;
one-axis direct requires127,819,776. Under universally favorable source
guards, W7 full-F2 would issue122,621,952 vertically or123,196,416
horizontally; W7 five-product would issue106,516,480. W6 full-F2 would
issue85,213,184. None of these hypothetical source outcomes has been
measured in this screen.

These generic dense figures are not strict lower bounds: real source zeros,
equality reuse and implicit padding can reduce work. Conversely actual range
guards, extra weights, transforms, bank conflicts and output work may remove
the benefit. W6 changes the model and requires complete output validation.
The unsplit baseline also changes weight/activation normalization groups;
matched numerical and strong geometric comparisons are separate.

[Per-layer rows](2026-12-01-sana-both-axis-weights.csv),
[full geometry, source/weight hashes and logs](statistics/2026-12-01-sana-both-axis-weights).
All archived objects were hash-verified and restored. Source5dd43235 is
retained by `snapshot/sana-both-axis-weight-screen-2026-12-01`.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_sana_axis_weights.py \
    --output results/sana-both-axis-weight-recheck
```

This is a prepared-weight screen, not an activation, perceptual-quality,
hardware timing or energy result. No new checkpoint was downloaded.
