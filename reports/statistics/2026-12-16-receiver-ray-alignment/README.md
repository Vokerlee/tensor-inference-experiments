# Ray alignment before a learned normalized receiver

The replay uses the [learned ConvNeXtV2 fc2 panel and the archived block-energy observer](../2026-12-16-block-energy-dual/README.md).
It keeps three K256 input blocks, 48 captured BF16 inputs, the
seven nonempty narrowing masks, and the imposed recomputed RMS
readout. The test compares positive proof scales for a fixed
candidate output under signed INT4 and INT8 activation rounding.
It preserves the affine bias and the positive RMS stabilizer.

## What the proof scale changes

For original and candidate affine outputs \(z,z'\), set
\(u=(z,\sqrt{n\epsilon})\) and \(v=(z',\sqrt{n\epsilon})\).
Multiplying \(v\) by a positive scalar leaves its unit vector
unchanged. For \(t>0\), a sufficient condition for componentwise
RMS readout error at most \(1/k\) is
\[
 4k^4\|tv-u\|_2^2\leq (4k^2-1)\|u\|_2^2.
\]
It follows from the tangent angle of a ball centered on \(u\).
The optimum over positive \(t\) has an explicit formula when
\(u^T v>0\). A constructed pure-gain test with positive epsilon
passes using the aligned radius and fails using the unscaled one.

The source candidate minimizes input displacement using the
original, quantized and residual vector energies, then rounds the
scale to 12 fractional bits. The projected candidate estimates
the analogous scale from the eight already observed output
directions. An exact-output diagnostic uses all output coordinates.
The evaluation also tries a small dyadic menu towards the source
candidate. It checks transformed block energies by direct
reconstruction, encloses the corrected projection with the
same INT8 probe observations, and includes the changed bias and
stabilizer in the bound. The unscaled comparison additionally
intersects two valid projection radii and is slightly stronger
than the frozen baseline.

| Activation width and tolerance | Exact visible readout | Exact augmented ray | Frozen observer | Updated unscaled observer | Source-aligned, projected-aligned or supplied output-optimal scale with observer bounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT4, 1/32 | 5 | 5 | 0 | 0 | 0 |
| INT4, 1/64 | 0 | 0 | 0 | 0 | 0 |
| INT8, 1/32 | 336 | 336 | 273 | 275 | 275 |
| INT8, 1/64 | 336 | 336 | 112 | 113 | 113 |

Each row contains 336 cases. The observed-scale comparisons
include an unscaled fallback. The gains over the frozen baseline
are already present at scale one. In the exact INT4 control at
1/32, four cases pass with the unscaled displacement, four pass
when the source candidate is also considered, and five pass with the
exact augmented ray.

For INT8 the exact ray reduces squared output displacement by
1.17%, 1.10% and 1.51% at the median for one, two and three
narrowed blocks respectively. The projected estimate reduces it
by 0.71%, 0.48% and 0.84%. The source estimate slightly increases
the median in all three groups. For three narrowed INT4 blocks
the source estimate increases median squared displacement by
66.3%, versus a 1.60% median improvement from the exact output
ray. These displacement statistics compare the individual scale
estimates before taking the unscaled fallback.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49860232436)
binds all 672 cases. The [first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49859828402)
checks the source comparison before the projected and exact-scale
controls were added. Both logs are in the [archive index](index.json).
The experiment uses a diagnostic receiver and gives no task,
target-cycle or energy measurement.
