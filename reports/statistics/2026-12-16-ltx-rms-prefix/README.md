# Causal compressed RMS numerator retention

Reuse 640 native 1,024-channel LTX convolution vectors from the
[archived captures](../2026-12-02-ltx-native-convolution-captures),
from four calls and two resolutions of one clip. Apply the RMS
receiver identified at the first decoder convolution in the
[graph audit](../2026-12-16-decoder-channel-readiness), with denominator
`sqrt(sum(x*x)/1024 + 1e-8)`. This receiver is imposed on all archived
vectors in the experiment. The inputs are archived BF16 values
stored in float32 containers. Their exact fallback is BF16. They
do not provide a test of a raw FP32 array accumulator.

## Policy and verification

Retain the first seven N128 panels. The last becomes available when
the denominator is computed, so its original numerator stays exact
and is not in the delayed payload. Keep the sum of squares from the
original inputs independently of the stored numerator codes. This
makes squared output RMS error exactly the stored numerator squared
error divided by `sum(x*x)+1024*epsilon`. The verifier compares this
using integers on a common dyadic grid and the stated rational
epsilon. A target running square sum and denominator arithmetic would
need its own rounding bounds and service model.

Each panel selects a containing power-of-two header. INT4 symmetric
code limit 7 uses 65 bytes per panel including its header. E4M3FN
uses 129 bytes with the same header convention. Exact BF16 uses 256
bytes. The causal policy admits the smallest format that fits its
remaining squared-error budget from observed prefix energy. The
experiment uses the epsilon share of the observed panels in the
prefix budget. The policies differ in the error charge used for
that decision:

- Measured sums the actual squared code reconstruction errors for
  candidate carriers on the live panel.
- Maximum charges one worst error for the observed maximum and
  applies that charge to every element of the panel.
- Exponent bins charges elements separately by the upper end of
  each occupied binary exponent bin, clipped to the observed maximum.
- Offline enumerates complete feasible allocations and verifies the
  minimum payload against all `3^7` combinations. It sees the future
  suffix and is a control for the attainable payload on these rows.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49706175405)
decodes source float32 words, reconstructs exact quantizer errors and
checks every admission and both corrupted controls. It covers the
measurement-based charge and conservative envelopes separately.

## Delayed payload results

Each exact seven-panel BF16 payload has 1,792 bytes, excluding
common running scale state, last-panel and working storage. Results
below are payload bytes per row over the 640 native vectors.

| Absolute output RMS limit | Policy | Mean | Maximum |
| --- | --- | ---: | ---: |
| 1/16 | Maximum | 1,668.17 | 1,792 |
| 1/16 | Exponent bins | 878.90 | 903 |
| 1/16 | Measured | 743.90 | 903 |
| 1/16 | Offline | 704.70 | 903 |
| 1/32 | Maximum | 1,789.42 | 1,792 |
| 1/32 | Exponent bins | 1,358.81 | 1,538 |
| 1/32 | Measured | 911.41 | 1,284 |
| 1/32 | Offline | 876.48 | 1,030 |
| 1/64 | Maximum | 1,792.00 | 1,792 |
| 1/64 | Exponent bins | 1,720.76 | 1,792 |
| 1/64 | Measured | 1,447.71 | 1,665 |
| 1/64 | Offline | 1,341.15 | 1,538 |

At RMS 1/16 the exponent-bin policy needs no exact panels, including
on all 160 positions of call 0, where it always uses 903 bytes. At
1/32, on the same call-0 vectors, the measured policy peaks at 1,030
bytes and the exponent-bin policy at 1,538. A maximum-only certificate
usually retains exact values. Actual measured-error arithmetic uses
additional decoding, subtraction and squared-error reduction per
candidate. The histogram policy needs per-value exponent observation,
bin counters and scalar bound reductions. These costs must be charged
in any physical time comparison.

A capacity illustration for the [panel-major witness](../2026-12-16-conv-panel-lifetime)
uses 128 spatial-call units and 12 positions per unit. Even adding a
nominal four bytes of scale state per position and 253,952 bytes of
pipeline scratch, the call-0 exponent-bin peak at 1/16 gives
1,647,104 bytes. The exact BF16 payload with the same allowances would
require 3,012,608 bytes. At 1/32, the measured and exponent-bin peaks
give respectively 1,842,176 and 2,622,464 bytes in this illustration.
This is size substitution under fixed scratch, with no price for the
new observers or altered vector engine. It does not show that the
winning panel-ready schedules at 24 or 32 calls become feasible or
preserve their cost, nor does it validate full-network accuracy,
physical encoding, latency or energy.
