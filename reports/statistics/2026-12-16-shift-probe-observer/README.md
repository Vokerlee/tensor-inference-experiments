# Shift-and-add probes on a learned RMS receiver fixture

The experiment reuses the [ConvNeXtV2 fc2 panel and physical block-energy bounds](../2026-12-16-block-energy-dual/README.md).
The learned affine panel has 128 outputs and 768 inputs in three K256
blocks. The normalized readout is an imposed diagnostic. The same 48
BF16 rows, seven masks per row, eight output directions and two
activation quantizers stay fixed. Only the input-side method of
observing the eight directions varies.

## Compiling a probe

Given a receiver row \(w\), observe \(s=a^T x\) and the input energy
\(E\). With \(d=a^T a\) and \(g=a^T w\), the dot product lies in
\[
 \frac{gs\ \pm\sqrt{(d\|w\|_2^2-g^2)(dE-s^2)}}{d}.
\]
This follows by projecting both vectors onto the span of \(a\).
The largest possible halfwidth at fixed energy is minimized by
maximizing \(g^2/d\). A code with \(p\) nonzeros including \(h\)
magnitude-two values maximizes that objective at fixed counts by
assigning the twos to the largest weight magnitudes and using
matching signs. The compiler scans allowable counts and requires
\(d=p+3h\) to be a power of two. This yields a sparse sign-and-shift
scan and a directed division by a power of two. A sign-only option
uses \(h=0\). The four-bit radical variant rounds the upper root
outwards to four significant binary bits.

The runtime comparison uses the precomputed complement bound from
the preceding experiment. It bounds every projection using the
new method, adds those bounds to the complement, and checks each
decision against the archived exact normalized comparison.
The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49858504665)
also exhausts 1,536 small coefficient-selection controls and
checks each observed interval against the direct learned dot
product.

## Results

The table gives certified 8-bit activation cases out of 336 at
each tolerance, with the four-bit radical unless stated otherwise.
Work columns refer to a single 768-element vector scan for all eight
output directions. The reference and residual are both observed in
the tested policy.

| Observer | Nonzero coefficient terms | Terms requiring a shift | 1/32 | 1/64 |
| --- | ---: | ---: | ---: | ---: |
| INT8 coefficient control | 6,144 dense products | — | 273 | 112 |
| Sign only, at most 128 terms per block direction | 2,240 signed terms | 0 | 58 | 5 |
| Sign and shift, at most 64 terms | 1,301 signed terms | 441 | 31 | 3 |
| Sign and shift, at most 128 terms | 2,408 signed terms | 776 | 92 | 9 |
| Sign and shift, at most 256 terms | 2,777 signed terms | 653 | 105 | 25 |
| Sign and shift, at most 256 terms, integer ceiling of radical | 2,777 signed terms | 653 | 115 | 30 |

No tested observer admits INT4 activations at either tolerance.
The best shift scan certifies 22.2% of the exact reference energy
at the median with the four-bit radical, compared with 67.5%
for the INT8 observer. Every tested shift scan touches all 192
direction/window pairs at the declared 32-element granularity.
This tests reduced observation arithmetic without assuming a
reduction in window traffic. The table excludes the original and
residual energy reductions, scalar interval operations, routing
and decisions. It does not measure chip time, energy, deployment
accuracy, or the cost of computing the four-bit root enclosure.
The [archive index](index.json) binds the source, captures and
results.
