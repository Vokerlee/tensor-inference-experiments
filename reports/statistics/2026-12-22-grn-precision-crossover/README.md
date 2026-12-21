# Can INT4 pay for a correction and still beat INT8 storage?

On these 18 captured GRN → FC2 boundaries, **16 input placements and 13
output placements fail even with ideal real factors and freely chosen
BF16 row exceptions**. Two early inputs escape exclusion. Moving the factors
to the narrower output leaves three additional cases open. No result here
demonstrates an implementable correction, latency gain or network accuracy.

| Stage | Positions × channels → outputs | Minimum dense rank across blocks (range) | Affordable ranks up to, input / output | Excluded with exceptions, input / output |
|---|---|---|---|---|
| 0 | 3136 × 384 → 96 | 79–87 | 85 / 93 | 1 of 3 / 0 of 3 |
| 1 | 784 × 768 → 192 | 171–179 | 96 / 154 | 3 of 3 / 3 of 3 |
| 2 | 196 × 1536 → 384 | 145–185 | 43 / 129 | 9 of 9 / 9 of 9 |
| 3 | 49 × 3072 → 768 | 46–48 | 12 / 46 | 3 of 3 / 1 of 3 |

The prediction of failure at every input was too strong. Stage 0 block 1
is informative. Its ideal dense error at the input cap is 1.229 times
the INT8 squared error. Giving back deleted rows their full energy makes
the bound zero. Clipping the leading singular values and combining with
the rank bound retains a floor of 1.082 even after optimizing the budget
split. Rows alone fail throughout. At stage 3 block 1 a change of gain
convention raises the dense requirement from 46 to 47, crossing the output
cap. A decision about precision therefore needs the vector operation too.

## Matched comparison

Use one existing 224 px Imagenette input to ConvNeXtV2 Tiny. Each native
capture is a separate starting point. Use all positions of every archived
[source and GRN scale](../2026-12-04-spatial-grn-transport/README.md)
and the corresponding [fixed W8 codes and FP32 group steps](../2026-12-04-grn-gain-placement/README.md).
The [signed update comparison](../2026-12-17-grn-signed-statistic-update/README.md)
concerns selected positions. This replay measures the whole output per call.
No changed activation propagates into the next call.

Round the source X to BF16, ties to even. Decode fixed W8 before projection.
Within each row segment of up to 256 channels, round to the nearest even
integer on the smallest covering power-of-two grid with limits ±7 or ±127.
Use unit scale for zero segments. Apply GRN gain
`a = 1 + gamma * column_norm(X) / (mean(column_norm(X)) + 1e-6)`
to both candidates and the reference. The common shift cancels.
For b bits measure `E_b = ((X - Q_b(X)) * a) @ W` in FP64. The local
target B is the squared Frobenius norm of E_8. The dense control recomputes
each candidate's gain from its own decoded source and updates B accordingly.
Row restoration is only modeled with the original gain held fixed.

For P positions, K channels and N outputs let d be K before W or N after W.
Charge g = 8 ceil(K/256) exponent bits per narrow row. Compare
`(P-t)(4K+g) + 16Kt + 16r(P-t+d) < P(8K+g)` in bits for t restored
rows and two dense factors of rank r. Grant real values at 16 bits per
entry, zero index cost and free knowledge of the reference. Shared gain
state cancels. Allow the best output correction of rank at most r even
when charging the input width. An input factorization can realize the
left projection of the input residual before W in real arithmetic.

Let T(r) be the squared singular tail of E_4 after r directions. For each
affordable r take the largest legal t. More exact rows can only help.
Clip singular values to the (r+1)-st value, zero beyond the spectrum.
Right multiplication by this contraction preserves T(r) and cannot
increase any retained-row residual. Extending a retained-row approximation
by zeros costs at most the sum H of the t largest clipped row energies.
The row exceptions themselves add at most t to rank. Thus every choice
costs at least max(T(r+t), T(r)-H) in squared error. Minimize over r.
This tests all subsets without searching them. The diagnostic SVD uses
unavailable reference outputs. No runtime SVD or extra product is assumed.

## Evidence and replay

[Summary](summary.tsv) gives dense required rank, budget ceilings, ideal
dense errors, row-only errors, the raw row-energy bound before strengthening,
combined bounds and the recomputed-gain requirement. Error columns are
ratios of squared errors to B. Only a floor strictly above one excludes
a candidate. [Profiles](profiles.json) contains both decompositions' tails,
manifest digests and curves of rank, maximum exceptions, raw and combined
ratios. The code checks each NPZ digest, both sides of each dense crossing,
and strict bit thresholds. These are floating-point diagnostics. No formal
interval enclosure is claimed.

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50922424906)
at `8c273be175d157e40b68d8e09945a6738be1927d` used Python 3.12.16
and NumPy 2.5.4. The [workflow](../../../.github/workflows/grn-precision-crossover.yml)
sets the limits. From the repository root with the pinned NumPy installed:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_grn_precision_crossover.py
python scripts/grn_precision_crossover.py --output /tmp/grn-crossover
```

The tests also enumerate all affordable subsets for three small synthetic
matrices. Reopen for a representation with different costs or a different
receiver obligation. Shared bases, compressed factors, direct residual codes,
changed schedules and fused production fall outside this storage comparison.
