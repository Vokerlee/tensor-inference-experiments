# Live affine ranges: useful source-error control, weak precision ceiling

A joint range rule improves source reconstruction relative to ordinary midpoint
centering, but this experiment does not support using it as a main traffic
optimization. All measured nonconstant rows fail even an optimistic geometric
screen for one additional precision bit at the existing resolution. Actual
nonzero operand-vector support stays unchanged. No modified full-network run
was warranted by that gate.

## Arithmetic and current-value controls

For one complex activation row, write its real and imaginary values as r[k]
and i[k], with K<=256. The fixed difference form uses the three integer operands
qr, qi and qr-qi. A common positive scale alpha and two signed integer centers
or, oi in[-127,127] give

```
qr = RNE(r/alpha)-or, qi = RNE(i/alpha)-oi.
```

RNE occurs before integer translation: moving an odd integer center inside
nearest-even rounding changes half ties. All three operand forms must fit
symmetric INT8. Six live extrema of r, -i and r-i determine scalar interval
constraints. `coherent_affine_range.py` intersects those intervals and tests
candidate power-of-two scales. The joint tie rule minimizes nonzero centers
before choosing a deterministic feasible pair. It does not evaluate a receiving
product or choose using reconstruction error.

Prepared sums Sr[n]=sum_k wr[k,n] and Si[n]=sum_k wi[k,n] of **quantized** weight
codes restore the removed source offsets after the usual three dots:

```
real += or*Sr-oi*Si, imag += or*Si+oi*Sr.
```

These are four possible scalar-vector correction terms, not another GEMM.
Centers cost two bytes per source row; sums cost four bytes per output/channel
group/orbit. Nonzero centers require correction service. All ordinary FP32
returns, scale applications, typed state and inverse costs remain. Independent
native-vs-INT64 tests cover both signs, K/N tails and intermediate bounds.
Represented original codes are bounded by254; the tested maximum restored
component is16,516,096, below the exact-integer FP32 limit2^24. This is a declared
integer numerical interface, not proof of photonic conversion exactness.

## Same-source results

Selection is the first12 unique(capture,input channels,output channels) in the
original frozen order: eight from capture0 and four from capture1. These are
reused SANA convolution inputs, not12 networks or independent generated samples.
There are4,320 complex rows across ten nonreal transform orbits and K groups.
The current arbitrary-scale fixed-difference encoder is the strong baseline.

| Current-source control | Total source SSE | Nonzero form rows |
|---|---:|---:|
| Existing arbitrary symmetric scale | 21,511.25 | 7,808 |
| Zero-centered power-of-two scale | 45,769.33 | 7,808 |
| Midpoint power-of-two scale | 37,902.20 | 7,808 |
| Mean power-of-two scale | 44,003.16 | 7,808 |
| Joint power-of-two scale | 35,115.92 | 7,808 |
| Arbitrary midpoint oracle | 17,648.18 | 7,808 |
| Arbitrary mean oracle | 21,205.40 | 7,808 |
| Arbitrary joint oracle | 16,302.08 | 7,808 |

SSE sums real and imaginary source reconstruction errors across every row;
operator error ratios are not averaged. Joint power-of-two ranges are finer
than midpoint ranges on84/4,320 rows. They use1,304 nonzero center components
and7,317 scalar candidate checks, at most three per row, in addition to the
live six-extrema reductions and eventual corrections. Replacing the existing
scale only when the planned joint power-of-two scale is finer yields source
SSE20,350.54; it is an offline source comparison, not an executed receiver.

The separate arbitrary-scale program enumerates65,025 center pairs per row.
It is an unavailable exhaustive opportunity oracle, **not** a proposed hardware
controller. Its observed joint SSE is24.22% below the existing encoder and7.63%
below its matched midpoint control. Every actual code reconstruction and mean/
midpoint center rule was independently replayed; scalar constraints pass. Global
endpoint optimality has not been independently proved. Original untracked-source
provenance and prototype hashes remain explicit in the supplementary archive.

## Precision ceiling and decision

For each row, let t be the smallest possible containing radius of r, -i and
r-i under unrestricted **real** centers. This optimistic radius has a closed
scalar expression in the six extrema, checked against independently enumerated
small-polytope vertices. It ignores integer-center limits and rounding costs.
With the existing scale alpha, the smallest observed ratio t/(126*alpha) among
3,584 nonzero-radius rows exceeds0.539506. This conservative lower bound
subtracts a worst-case FP32 signed-sum observer rounding allowance before
forming the ratio. A seven-bit version using the same
one-LSB guard rule requires t/(126*alpha)<=62/126, approximately0.4921.
No evaluated nonconstant row passes, even before integer restrictions and cost.
The736 zero-radius rows are excluded; their baseline support is already absent.

This rules out that specific same-resolution, no-clipping lower-bit mechanism
on this sample. It does not rule out tolerating larger error, clipping, other
networks or a different representation. Same INT8 width and lower source SSE
do not establish fewer physical transactions or better final network quality.
There is no receiving/full-decoder accuracy, hardware energy or timing result
for the affine candidate. Retain the component and the negative gate; do not
build a costly full controller solely from this source-error improvement.

## Established comparison boundaries

[CentriQ](https://arxiv.org/html/2610.06260v1) already restores a live mean using
prepared **original-weight** sums, bypassing quantizer error on that branch.
Our coded-weight correction and mean-only source control are not a reproduction
of that stronger method. [NVDLA](https://nvdla.org/hw/v1/ias/unit_description.html)
also documents affine offset corrections.
[Geng et al.](https://www.nature.com/articles/s41467-026-70319-0) cover trained
algebra-aware complex quantization; publisher-indexed training/method sections
were read. [Lee et al.](https://doi.org/10.1145/3613424.3614287) describe polar-aware
complex quantization with hardware/scheduling in the institutional abstract;
the full circuit was not read. Broad centering, coherent complex quantization
and their hardware realization cannot be claimed new from this experiment.

## Evidence and reproduction

[Complete row statistics, source snapshots and hashes](statistics/2026-12-08-coherent-affine/README.md).
The main screen was executed at clean commit `f3eb23e2`, with the original frozen
work identity verified. Run `scripts/probe_coherent_affine_ranges.py --parent
results/raw-winograd-frontends-20261206/report.json --output results/<new-name>`
from a clean experiments checkout with the recorded frozen inputs available.
No new models, captures or output arrays were downloaded or stored.

Jobs enforce3GiB hard memory,2.5GiB soft memory, no swap, two CPUs and at least
4GiB Windows-host free space. Main source screen peaks at1,842,327,552 bytes;
exhaustive oracle at2,215,550,976 bytes. All high/hard-limit/OOM events are zero.
Host execution times are not chip timing. Unit coverage includes exhaustive
small-bound integer feasibility, an independent continuous-radius check, RNE
parity, native integer restoration and a statistics-only report fixture.

The complete inherited scope plus the26 new cases passes1,504 tests, with two
existing dependency warnings. [Evidence audit](statistics/2026-12-08-coherent-affine/evidence.json)
checks all four compressed payloads, nine historical source hashes, three
supplementary prototype hashes and the rounding-safe precision ceiling.
