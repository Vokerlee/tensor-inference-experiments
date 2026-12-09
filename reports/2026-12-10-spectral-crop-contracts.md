# Spectral energy, receiving weights and the valid convolution region

A full Fourier-output error metric can accept a truncation whose relative
error is much larger on the valid convolution output. A rational four-point
example separates the two metrics without floating-point noise. An independently
checked conservative guard is sound on the constructed grid but admits no
inexact case. These are diagnostic results, not a new inference optimization.

## Exact constructed comparison

Take input `[1, 0]` and a convolution kernel `[255/256, 1/256]`, both padded
to length four. Their full convolution is `[255/256, 1/256, 0, 0]`. Retaining
only its DC Fourier coefficient reconstructs `[1/4, 1/4, 1/4, 1/4]`.
The valid length-one convolution output is the second value.

| Metric | Exact value |
|---|---:|
| Squared relative error on all four outputs | 24321/32513 |
| Valid reference value | 1/256 |
| Valid approximate value | 1/4 |
| Relative error on the valid output | 63 |

Thus a full-output relative budget of 9/10 accepts, while the same budget on
the value actually returned does not. This is a legal two-tap scalar example;
it is not an observed frequency in a neural network.

Another constructed example retains 65536/65537 of the input spectral energy
but loses the same fraction of output squared norm after frequency-dependent
weights. Source spectral energy, receiving error and hardware energy must be
kept distinct.

## Complete finite grid and independent replay

The grid enumerates all 256 input/kernel combinations drawn from
`{-1, 0, 1, 1/256}` and all eight conjugate-symmetric frequency masks: 2048
fixtures. A second run adds four prespecified relative budgets. The producer
checks exact convolution and full-output Parseval identities. The independent
auditor starts from the direct convolution and explicit Fourier coefficients;
it imports no producer code and verifies every record and decision.

The conservative guard compares an omitted full-output energy bound against
scaled energy of the approximate valid output. It includes the difference
between approximate and reference denominators. A zero reference is recorded
explicitly, without an epsilon denominator.

| Relative budget | Guard admissions | Admissions with nonzero omitted energy | Actually feasible cases with nonzero omitted energy | Invalid full-norm admissions |
|---|---:|---:|---:|---:|
| 1/100 | 622 | 0 | 114 | 0 |
| 1/10 | 622 | 0 | 114 | 0 |
| 1/2 | 622 | 0 | 822 | 72 |
| 9/10 | 622 | 0 | 922 | 200 |

All 8192 corrected-guard decisions have zero invalid admissions. That is not
evidence of a useful controller: all admissions have zero omitted energy,
whereas feasible inexact cases exist. Full-norm false admissions and corrected-
guard conservatism are separate failure modes. The counts concern an exhaustively
enumerated small grid, not a population or benchmark accuracy.

## Reproduction and scope

The [72784-byte evidence capsule](statistics/2026-12-10-spectral-crop/README.md)
preserves both complete reports, executed/public source bindings and guarded
resource receipts. GPU-free independent replay uses only the standard library.
All computations use exact rational Gaussian numbers; finite FFT roundoff,
quantized weights, larger transforms and hardware timing are outside the test.
No models, weights, packages or activation captures were downloaded.

Relevant primary comparators include [band-limited CNNs](https://proceedings.mlr.press/v97/dziedzic19a.html),
[FlashFFTConv](https://proceedings.iclr.cc/paper_files/paper/2024/file/281190d87732639e63bc19dedd7d711b-Paper-Conference.pdf),
[adaptive neural-operator execution](https://arxiv.org/html/2611.23440v1), and
[spectral RRAM convolution](https://doi.org/10.1109/TVLSI.2025.3644141).
Elementary norm identities and cropping effects are not claimed as new theory.
A useful online policy would still need a sufficiently informative, inexpensive
observer, a legal complete schedule and an advantage over strong fixed paths.
This result alone justifies neither new neural campaigns nor hardware savings.
