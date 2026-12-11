# Whole-output information: a narrow ideal window, not a deployed gain

This control recomputes complete matrix-operation radii and output norms on existing captures. The two ConvNeXt V2 fc2 cases have M128/K768/N192; six SANA last-FFN cases have M16/K2880/N1152 across three blocks and two steps. The total is 352 rows. Both the exact old source selections and the earlier N128-only moments/RNE controls were reproduced before full-output interpretation.

[Hosted run 48803499767](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48803499767) passed 11 tests, independent replay of 311,040 region decisions and all costs, and eight historical N128 controls. The source is `cafc9f279198e04647278341f70d9fe94b0b9eea`, pinned by `snapshot/full-output-opportunity-2026-12-11`.

## Result

The primary Gershgorin receiver coefficient with a source bias cap admits no good-event A8 cohorts at either 2% or 5% relative tolerance for source risks 0.01 and 0.001, in either family. Full output width therefore does not rescue that primary bound in these captures.

With the tighter numerical spectral coefficient, SANA at 5% does retain a small optimistic window. At source risk 0.001, A8 has four no-good-acceptance, one unresolved and one definite-good-acceptance cohort. The source bias cap, measured source-bias norm and true output-bias variant give the same selected counts: the window does not require the forbidden runtime bias GEMM. At 2%, even this coefficient has no such cohorts.

Counts below are no-good / unresolved / definite for complete cohorts, using the pre-coin portfolio and source risk 0.001. The full capsule also preserves 0.5% and 1% budgets and the other source risks.

| Family | Input bits | Relative budget | Gershgorin + source bias cap | Numerical spectral + source bias cap |
|---|---:|---:|---:|---:|
| convnext | 4 | 2% | 2/0/0 | 2/0/0 |
| convnext | 4 | 5% | 2/0/0 | 2/0/0 |
| convnext | 6 | 2% | 2/0/0 | 2/0/0 |
| convnext | 6 | 5% | 2/0/0 | 2/0/0 |
| convnext | 8 | 2% | 2/0/0 | 2/0/0 |
| convnext | 8 | 5% | 2/0/0 | 2/0/0 |
| sana | 4 | 2% | 6/0/0 | 6/0/0 |
| sana | 4 | 5% | 6/0/0 | 6/0/0 |
| sana | 6 | 2% | 6/0/0 | 6/0/0 |
| sana | 6 | 5% | 6/0/0 | 6/0/0 |
| sana | 8 | 2% | 6/0/0 | 6/0/0 |
| sana | 8 | 5% | 6/0/0 | 4/1/1 |

## Paid-prefix opportunity

The model places all probe channels and useful real outputs in the first low-precision N128 panel. With B probe channels, acceptance needs ceil((N+B)/128) low panels; rejection discards the low result and performs the complete coherent reference. Source-retention footprints are recorded separately and are not assigned a measured cost. A4/A6 use the same proposed integer K256 carrier as A8, with no extra low-bit throughput assumed. Existing FP8 support is not assumed to be INT8 support.

At B24 and paired-reference price one, the ideal early exact candidate-norm gate has these service-cost brackets at source risk 0.001. The baseline BF16 issue demand is normalized to one; lower is better.

| Family / coefficient / budget | Ideal service cost lower–upper |
|---|---:|
| convnext / gershgorin / 5% | 1.249250–1.250000 |
| sana / gershgorin / 5% | 1.057493–1.057971 |
| sana / spectral_numerical / 2% | 1.057493–1.057971 |
| sana / spectral_numerical / 5% | 0.898232–0.978341 |

The favorable SANA interval is about 0.898–0.978, before observer, storage, programming, pipeline and memory costs. At source risk 0.01 the selected region counts are four no-good and two definite, with an ideal interval about 0.895–0.900. These are bracketed costs of an unpaid early-norm oracle, not measured stochastic acceptance or a real sketch guarantee. A finite norm witness may accept fewer cohorts.

The output tail matters: N192 can fit B24 into its existing two panels, while B96 requires three. N1152 is an exact multiple of 128, so either B adds a panel. The K2880 tail uses 12 low versus 23 high groups rather than an exact factor of two. At unit paired-reference price the corresponding ideal break-even acceptance thresholds are one third for N192/B24 and 4/33 for N1152. All paired-reference prices 1, 1.25 and 1.5, both slot counts, and row/cohort contracts are archived.

## What remains unproved

The numerical spectral coefficient is derived from static weights and could in principle be prepared as metadata without activation calibration. It is not intrinsically an unavailable runtime norm. Its safe finite preparation, setup cost and storage format were not validated here. Gershgorin and spectral metadata differ by factors of about 3.5–7.6 in the selected operators; this distinction is relevant to implementation choice.

The finite P256 source model has its declared rounding bias. MGF/portfolio use requires a conditional joint independent law; no native generator is implemented by this screen. The exact candidate norm is an early-information oracle, while true reference norms are used only offline to bracket acceptance. Whole-cohort fidelity does not imply a separate guarantee for every row. Additional high/low kernel arithmetic error is set to zero as an optimistic control.

Both references use the same full-domain reconstructed W8 matrix and BF16-cast source. Full-domain weight scales can differ from N128-only scales; the partial controls are recomputed under their own original scale domain, not silently reused. Affine biases, nonlinear consumers, final neural-network quality and hardware energy are separate questions. None was measured here.

A boundary regression also corrects the recorded POT exponent for an all-zero group: its actual unit scale now records exponent zero. The previous conservative source-bias cap is retained, and all eight historical controls still match. Historical reports and source snapshots are preserved.

Only four selected weight intervals, 20,496,384 bytes in total, were read on the transient hosted runner. Producer/auditor peak RSS were 280,780/228,044 KiB; their 5.92/4.91-second wall times describe hosted reproduction resources. No local numerical job, new inference, model cache, paid runner or artifact upload was used.

[Complete result evidence](statistics/2026-12-11-full-output-opportunity/README.md) and [the exact existing input rows](statistics/2026-12-11-full-output-inputs/README.md) are retained.
