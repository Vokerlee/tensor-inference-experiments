# Prepared source metrics: exact limits beyond a failed Jacobi choice

This static comparison asks whether inexpensive prepared source metrics can repair the poor conditioning seen in complete operators. It uses the same six structurally injective W8 matrices from the [earlier control](2026-12-11-full-operator-geometry.md); two contractions are structurally excluded. No activation data, model inference or new GEMM weights are introduced. These are comparison controls, not a selected per-network precision schedule.

All 14 tests, 18 spectra and six exact necessary-target witnesses passed independent replay in [hosted run 48798447033](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48798447033). Source `368a3ca9c3cea6dcd226c8105b154e5968c8ba9f` is pinned by `snapshot/diagonal-metric-geometry-2026-12-11`.

## Result

| Operator | Plain κ₂ | Group K256 metric κ₂ | Coordinate Jacobi κ₂ | Necessary lower κ₂, approximate display | Largest exactly excluded target |
|---|---:|---:|---:|---:|---:|
| convnext `stages.1.blocks.0.mlp.fc1.weight` | 10.63 | 10.63 | 9.63 | 3.89 | κ₂ ≤ 2 |
| convnext `stages.3.blocks.0.mlp.fc1.weight` | 24.84 | 24.83 | 24.71 | 6.71 | κ₂ ≤ 4 |
| sana `transformer_blocks.0.ff.conv_inverted.weight` | 69.34 | 69.10 | 76.15 | 14.22 | κ₂ ≤ 8 |
| sana `transformer_blocks.27.ff.conv_inverted.weight` | 36.35 | 36.32 | 33.87 | 7.55 | κ₂ ≤ 4 |
| sana `transformer_blocks.0.attn1.to_q.weight` | 69573.90 | 69579.74 | 61193.67 | 845.05 | κ₂ ≤ 256 |
| sana `transformer_blocks.27.attn1.to_q.weight` | 28364.80 | 28336.93 | 27127.04 | 1374.19 | κ₂ ≤ 1024 |

Group weighting barely changes the tested condition numbers. Coordinate Jacobi scaling helps some matrices and worsens the first SANA joint expansion. A failed Jacobi choice alone would not exclude all positive diagonal choices: [Jacobi optimality for the omega criterion differs from kappa-optimality](https://arxiv.org/html/2509.23439v1). The exact witnesses provide a stronger necessary control.

For the first SANA query, every positive diagonal source metric fails the declared condition target κ₂ ≤ 256; for the later query it fails κ₂ ≤ 1024. These claims are exact rational target exclusions. The displayed square-root lower bounds are rounded for reading and are not the decision predicates. The results constrain uniform conditioning controls, not all quantization algorithms, candidate classes or input distributions.

## Why inverse accuracy is not a premise

Write the fixed real matrix as W and let G = WᵀW. For any positive diagonal D, the observation metric uses xᵀDx, qᵀDq and xᵀDq, while the actual GEMM operator remains W. If G is positive definite, the quantities hᵢ = Gᵢᵢ(G⁻¹)ᵢᵢ are invariant under diagonal congruence. [Kantorovich’s inequality, equation (1)](https://nvlpubs.nist.gov/nistpubs/jres/64B/jresv64Bn1p33_A1b.pdf) then bounds hᵢ by (κ₂ + κ₂⁻¹)²/4.

An approximate inverse only proposes a coordinate i and a vector t. Completing the square gives (G⁻¹)ᵢᵢ ≥ 2tᵢ − ||Wt||² for every t. Thus h₀ = max{1, Gᵢᵢ(2tᵢ − ||Wt||²)} is a valid necessary-control witness. A target T is excluded when h₀ > (T² + 1)²/(4T²). This classical variational/Kantorovich consequence is not claimed as a new general inequality.

The search vector is rounded onto a bounded 30-bit dyadic lattice. Coherent W8 coefficients are aligned to an exact common power-of-two lattice. Integer products use an all-prefix absolute bound before int64 execution; squared sums and target comparisons use arbitrary-precision integers and rational arithmetic. The independent auditor repeats every row dot with Python integers. No approximate inverse, eigenvalue or positive-definiteness certificate is assumed by the exclusion: if W is singular, its full-source condition is already infinite; otherwise the stated inequality applies.

Numerical inverse infinity residuals range from about 3e-14 to 5.54e-7 in these cases. They are retained as diagnostics, not used to turn floating inverse entries into certified bounds. All exact vectors, products, rational numerators/denominators and every tested target are archived.

**The inversion and witness matrix-vector products are offline research diagnostics. They are not proposed as extra GEMM work in a runtime controller.**

## Observation cost and interpretation

Plain D = I uses no coefficient metadata. Group D uses the mean column energy within each valid K256 group; the final tail is not padded when forming that mean. Coordinate D uses each column energy. The archived spectra and coefficients describe the resulting source metric.

For K1152, the group coefficients occupy 40 bytes and the coordinate coefficients 9,216 bytes in the research FP64 representation. These are metadata footprints, not per-row traffic: reuse and delivery need a physical schedule. In one explicit arithmetic schedule, the group metric adds 15 coefficient products per source/candidate row pair after unweighted group sums. The coordinate metric adds 2,304 products by reusing D*x and D*q. These counts exclude the common underlying norm/cross-product accumulations and are neither minimum energy estimates nor cycle predictions. Native reduced-width coefficients would need their own error analysis.

A smaller condition number does not leave the observed source-error ratio unchanged: ||q-x||D/||x||D changes with D too. Consequently none of these tables establishes a better admission rate or final neural-network accuracy. Affine bias, nonlinear GLU branches, regularized normalization and finite device accumulation retain separate contracts.

## Reproducibility and failed predecessor

The six weight payload hashes and all shared K256 W8 exponents match the earlier fixed operators. Only 41,877,504 selected bytes were read on a standard public hosted CPU runner; no checkpoint payload was archived or downloaded locally. Numerical spectra agree between producer and independent auditor within a maximum relative difference of 1.641e-15. All six exact witnesses were replayed across 18,432,000 integer product terms.

The first run passed 13 tests and the producer, then failed strict reconstructed-weight byte identity. The independent reconstruction had converted rounded values to integers before converting them back, losing negative-zero sign bits. The corrected audit preserves the floating RNE signs while retaining separate exact integer coefficients; a focused regression raises the test count to 14. The failed source and full log remain pinned. Its capsule step was skipped, so no complete result capsule is claimed for that failed attempt.

Corrected producer/auditor peak RSS were 438,136/445,248 KiB within the 1 GiB address-space cap; wall times were 8.24/5.74 seconds. These are hosted reproducibility resources, not target-chip performance. No cache or artifact upload, local numerical job, final-quality measurement or hardware-energy result is claimed.

[All spectra, coefficients, witnesses, failure log and successful audit](statistics/2026-12-11-diagonal-metric-geometry/README.md) are retained.
