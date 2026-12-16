# Causal delayed-numerator coding through SiLU

Use 320 captured LTX convolution vectors from calls 0 and 9 at two
resolutions of one clip. Apply the RMS normalization and SiLU structure
examined in the [late-scale graph audit](../2026-12-16-decoder-late-scale).
Retain the original square sum and use the exact same real normalization
scalar in the reference and in the rounded-numerator path. The actual
LTX modulation values are unavailable. Use three predefined real affine
fixtures after RMS: identity, shift -1/2, and the channel-periodic
(gain, shift) pattern `(1,-1/2), (2,0), (-1,1/2), (-2,0)`. This produces
960 vector/fixture cases. Native normalization and modulation rounding,
network accuracy and downstream matrix accumulation are outside the test.

## Admission and verification

Causally choose a retained format for each of the first seven N128
panels; the eighth is exact at delivery. The options and header
accounting match the [RMS-only test](../2026-12-16-ltx-rms-prefix):
65 bytes for INT4, 129 for E4M3FN and 256 for the archived exact BF16.
For a prefix with original energy `E`, the pending RMS scale is at
most `sqrt(n/(E+n*epsilon))`. The full `n*epsilon` is available at the
start. For a lane, use a derivative bound on the interval between its
two possible affine arguments. Charge its numerator squared error
weighted by the squared affine gain and the derivative bound. Compare
summed weights against the prefix energy and target squared RMS.

- Global uses the uniform SiLU derivative ceiling `8/7`.
- Sign uses `1/2` on lanes certified nonpositive and `8/7` elsewhere.
- Prefix uses the observed energy to check upper argument thresholds
  `0`, `1/2`, and `1`, with derivative ceilings `1/2`, `3/4`, and `1`.
  The tests square nonnegative sides and need no square root or exp.
- Bins bounds the local reconstruction errors and the upper argument
  by ranges in each binary exponent, sign and fixture group. The first
  three observers measure actual code reconstruction error per lane.

The independent [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49708301599)
rebuilds the dyadic inputs and quantizer codes, checks every integer
admission and compares with a separate binary64 SiLU evaluation. It
rejects a modified format index and a modified payload. Native BF16
cast equivalence or finite hardware exp bounds are not claimed.

## Delayed payload results

Each exact seven-panel BF16 payload has 1,792 bytes, excluding common
statistics, last-panel and working storage. Mean bytes by fixture and
policy at absolute post-SiLU RMS limit `1/32`:

| Affine fixture | Global | Sign | Prefix | Bins |
| --- | ---: | ---: | ---: | ---: |
| Identity | 979.33 | 809.36 | 777.16 | 1,056.04 |
| Shift -1/2 | 979.33 | 809.36 | 759.16 | 1,036.12 |
| Periodic gains and shifts | 1,305.43 | 1,149.46 | 1,130.39 | 1,516.17 |

At `1/32`, prefix retains at most 1,030 bytes in the identity and
negative-shift fixtures. The peak is 1,411 bytes for the periodic
fixture. The 160 call-0 identity positions have mean 913.31 and peak
1,030 bytes under prefix; bins has mean 1,248.28 and peak 1,411.
At `1/16`, bins is better than the global measured bound for the identity
and negative-shift fixtures, although it still retains more than the
measured prefix policy. At `1/64` the grouped estimator's mean stays
above 1,500 bytes in all fixtures. The archive retains all outcomes.

The prefix certificate is a real-arithmetic guarantee for these
receivers. A format choice exploiting it must pay for gain/shift
readiness, decoding or range observation, and one shared RMS reduction.
The different fixtures illustrate sensitivity to modulation. They do
not predict runtime coefficients or a complete LTX schedule. No
operator latency, energy or deployment accuracy is measured.
