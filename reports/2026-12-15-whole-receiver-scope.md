# Complete receiver scope improves an envelope, but does not remove anisotropy

For one saved complete expansion receiver, an exactly verified global scalar
error envelope is strictly smaller than the sum of ideal output-panel spectral
envelopes. The same calculation shows substantial directional variation in
the full receiver. Panel scope accounted for part of the conservatism; it was
not the only difficulty. This is a finite structural diagnostic using classical
spectral bounds, not a new quantization algorithm or a neural-quality result.

[First hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49595689547),
job `152724917859`, attempt 1, source
`7347d9c952e93f87970ac2bb09f7d6aaaca8ac7b`.
[Complete exact endpoints, proposed frames, probes and log](statistics/2026-12-15-whole-receiver-scope/index.json).

## The actual claim and input

The operator is the complete saved `stages.1.blocks.0.mlp.fc1`, with 768
outputs and 192 inputs. All six consecutive 128-output panels are included.
Code arrays are padded to 256 only for storage. The retained INT8 codes and
FP32 steps reconstruct the original bank's finite FP32 coefficients, with
padding trimmed. This is the fixed reconstructed W8 bank, not the original
trained weights or an admitted native BF16/FP8 kernel.

For this decoded matrix `V` and an arbitrary real source error `e`, the query
is a bound on the **whole-output squared error** `||V e||²`. Writing
`G = VᵀV`, `E = ||e||²`, the global scalar bound is `lambda_max(G) * E`.
The panel-sum bound uses `sum(lambda_max(VpᵀVp)) * E`. Both address this same
whole-output claim. A separate budget for every panel is a different claim.
No activation values, quantizer admissions or reference-output denominator
were acquired in this experiment.

## Exact verification, not trusted eigensolver convergence

A fixed eight-sweep binary64 Jacobi routine proposes a frame `Q`; it is not
assumed orthogonal. Exact dyadic products form `S = QᵀQ` and `H = QᵀGQ`.
Gershgorin bounds with a strictly positive lower bound on `S` certify spectral
endpoints by generalized Rayleigh quotients. Panel probes independently give
exact lower bounds on each panel's largest eigenvalue.

The auditor imports none of the candidate modules. It reconstructs every FP32
coefficient with integer nearest-even rounding, checks its saved word identity,
and forms `H` by the different expression `(VQ)ᵀ(VQ)`. It verifies every
reported case, panel, exact endpoint, witness and conditional geometry field.
Two small known-spectrum controls and all eight prescribed corruption/refusal
controls passed. Approximate-and-certify spectral methods are established;
this bounded standard-library implementation is a diagnostic tool.

## Scientific result

The saved record certifies `full_upper < sum_panel_lower`, so the global
envelope is strictly better even than the sum of the **ideal** panel norm
envelopes. The report retains an exact nonempty interval of squared budgets
at unit source SSE where that distinction changes the scalar-bound decision.
This is not an observed admission frequency or a claim that those source
errors occur in a neural quantizer.

Approximate decimal readings of the exact rational endpoints are:

| Quantity | Approximate reading |
|---|---:|
| Smallest full-Gram eigenvalue | 0.082 |
| Largest full-Gram eigenvalue | 9.37 |
| Sum of certified panel maximum lower bounds | 12.9 |
| Full-Gram spectral condition | 114 |

These are hand decimal readings for presentation; the archived rational
endpoints are authoritative. Both sides of the extremal enclosures are
retained, not just numerical eigenvalue estimates. The condition refers to
`G`, not directly to `V`; its ratio describes **squared** amplification.

The complete receiver therefore does not justify replacing directional
receiving loss by a fixed multiple of source SSE with near-unit uncertainty.
This does not prove that a source-only bound is useless at every budget, that
actual quantization errors attain the extremal directions, or that a costly
directional observer is beneficial. Those are different empirical/cost claims.
The stronger global norm bound must be included in later comparisons.

## Service, provenance and limits

The selected input archive contains only two verbatim NPY members and occupies
132,848 bytes. The complete result archive is 368,153 bytes with six members;
the original hosted log and source/input identities are preserved. No model,
package or dataset was downloaded. No numerical calculation ran locally.

Host wall times were 9.79 s for production, 5.72 s for the independent audit
and 5.77 s for the corruption controls. Recorded peak RSS was respectively
53,344, 48,744 and 48,592 KiB. These describe the verifier, not target hardware.

The recorded conditional geometry has 12 BF16 versus 6 FP8 row issues for one
row at N768/K192. Native coefficient admission and arithmetic remain unproved;
the geometry is not a speed or energy measurement. Both arguments share 2 MiB,
results have 2 MiB, general on-chip memory is 64 MiB, and each exposed output
vector is 128 FP32 words. No M128 constraint or unspecified RHS port is assumed.

Keep the positive scope result and the negative near-isometry result together.
Do not launch a layer/rank sweep or build another low-rank kernel just because
the verification passed. A next method needs a distinct, affordable information
source and an explicit quality/risk contract against equally optimized global
norm, weighted-source, direct-query and no-query controls. The general apparatus
and final research contribution remain open.
