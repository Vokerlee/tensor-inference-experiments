# Complete operators: rank permits a bound, conditioning limits its value

This static control tests whether simple prepared full-domain spectral metadata can replace an output-norm observation before GEMM. Eight prespecified operators from two previously used pinned model revisions were evaluated without activations or model inference. It measures the applicability of classical norm/angle controls, not a new inference algorithm.

All 12 analytical/HTTP tests and independent reconstruction of 32 complete spectra passed in [hosted run 48794409299](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48794409299). The numerical source is pinned by `snapshot/full-operator-geometry-2026-12-11` at `ffc55e8f049d30f7a16c0ab5d16a7718e3b05cd6`.

## Result

| Operator | Full N × K | Checkpoint κ₂ | Shared-POT W8 κ₂ | W8 weight reconstruction error |
|---|---:|---:|---:|---:|
| convnext `stages.1.blocks.0.mlp.fc1.weight` | 768 × 192 | 10.71 | 10.63 | 2.303% |
| convnext `stages.1.blocks.0.mlp.fc2.weight` | 192 × 768 | noninjective | noninjective | 3.900% |
| convnext `stages.3.blocks.0.mlp.fc1.weight` | 3072 × 768 | 26.54 | 24.84 | 5.095% |
| sana `transformer_blocks.0.ff.conv_inverted.weight` | 5760 × 1152 | 70.36 | 69.34 | 3.072% |
| sana `transformer_blocks.27.ff.conv_inverted.weight` | 5760 × 1152 | 36.68 | 36.35 | 3.025% |
| sana `transformer_blocks.0.attn1.to_q.weight` | 1152 × 1152 | 141655.72 | 69573.90 | 2.783% |
| sana `transformer_blocks.27.attn1.to_q.weight` | 1152 × 1152 | 15723.37 | 28364.80 | 4.408% |
| sana `transformer_blocks.0.ff.conv_point.weight` | 1152 × 2880 | noninjective | noninjective | 3.511% |

The four complete expansions have positive numerical lower spectra, whereas every corresponding first 128-output panel is structurally noninjective. This is the domain missing from the earlier N128-only tests. Full width therefore restores a possible pre-GEMM bound; it does not make the matrix an isometry. The two contractions have zero full-source lower bounds by dimension. All six injective linear operators have negative scalar Gershgorin lower bounds; a trivial Gershgorin test cannot certify their positive numerical minima.

The two SANA square queries are numerically injective but poorly conditioned. Centering their complete output space removes at least one source direction, so the centered full-space lower bound is zero. This centered case is a geometry control, not a claim that those queries use LayerNorm instead of their actual normalization.

## What a scalar source control would require

For a bias-free real linear map `y = Wx` with nonzero x, a coherent candidate `z = Wq` with the SAME W obeys `||z-y||/||y|| ≤ κ₂(W) ||q-x||/||x||`. Positive lower and upper singular bounds must be valid on the complete declared source/output domain. The corresponding half-angle control is classical [Lin–Sinnamon, Theorem 2.4](https://www.math.uwo.ca/faculty/sinnamon/pdf/wielandt.pdf). The saved angular thresholds are homogeneous zero-epsilon geometry controls, not a complete regularized-normalization policy.

At a 5% relative output tolerance, the W8 expansion controls demand source-relative errors no larger than about 0.470%, 0.201%, 0.0721% and 0.138%, respectively. The two W8 square queries demand approximately 0.0000719% and 0.000176%. These are diagnostic sufficient thresholds, not observed activation errors or measured rejection rates. Poor conditioning blocks a useful *uniform scalar* control for many inputs; it does not rule out conditional, direction-sensitive or empirical-quality policies.

Affine biases are substantial in the expansions and recorded separately in the full report. The homogeneous limits cover their linear components only. A complete affine policy needs a matched bias-aware lower witness or an augmented-domain argument. The SANA joint GLU expansion also includes both branches before nonlinear gating, so its linear spectrum is not a bound for the full gated block.

## Reference and scope

Each original checkpoint matrix was compared with an unclipped nearest-even signed W8 reconstruction using one power-of-two step per K256 group across the COMPLETE output domain. This is a fixed research reference, not a statement that an existing FP8 device supports INT8. It preserves one coherent matrix across all output panels. Its scales can differ from earlier independently prepared N128 references; the old error/admission counts cannot be transferred to it.

The reported weight reconstruction differences are Frobenius-relative errors versus checkpoint weights. Improved conditioning after reconstruction is not evidence of improved neural-network accuracy: rounding changes the operator and can move a tiny singular value. No activation calibration, candidate source errors or final task outcomes were measured.

All spectra use FP64 Gram/eigenvalue calculations, not outward-rounded finite spectral enclosures. The independent auditor decodes parameter bytes separately, computes POT steps through a different expression and forms centered Grams directly rather than through a rank-one subtraction. Both use NumPy/LAPACK. Maximum relative spectrum disagreement was 2.383e-15; this agreement does not certify positive definiteness in hardware arithmetic.

Only the selected 49,142,016 weight/bias bytes were read on a standard public hosted CPU runner. No full model was downloaded, no checkpoint payload was archived, and no local numerical work was performed. Producer/auditor peak RSS were 287,476/299,372 KiB within the 1 GiB address-space cap. Their 6.76/6.92 seconds are reproducibility resources, not target-chip performance.

This result separates three issues: legal operator domain, numerical conditioning, and the cost/information available to the decision. It does not evaluate a weighted source metric, sparse probe, quantizer-constrained sharp bound, adaptive policy or physical energy saving.

Complete spectra, scale exponents, source identities, bias norms, thresholds, audit and reconstructible log are retained in [the evidence directory](statistics/2026-12-11-full-operator-geometry/README.md).
