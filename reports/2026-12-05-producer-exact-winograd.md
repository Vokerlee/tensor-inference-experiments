# Exact producer codes: correct integer transforms, shared packing benefit

Integer F2 input transforms can preserve the producer-coded source on all48
tested operators. Their apparent matrix-work advantage over a fixed large-range
post-transform quantizer disappears against a stronger floating-transform
baseline with exact dyadic packing. This is a useful implementation/control
result; no unique matrix saving or new quantization algorithm is established.

## Compared representations

Each pixel and128 source channels share a current absmax power-of-two scale
with symmetric eight-bit codes. The frozen6x6 captures fully define these cells;
larger producer spatial cells would require context outside each capture.

For every F2 window and physical K256 group, both128-channel producer subgroups
and all16 spatial cells contribute to a common exponent. Six bits of integer
headroom permit exact left shifts; larger exponent spreads require nearest-even
right shifts. On the tested data, maximum spread is five and no source value
changes during alignment. This does not undo the initial producer quantization.

The integer B transform is bounded by32512. A signed radix256 representation
uses two INT8 source parts and one prepared post-transform W8 bank. Low bytes
may be−128. Products reconstruct in INT32, then apply the source exponent and
prepared weight scale, ordered K accumulation and the original FP32 inverse.
There is no second activation quantizer after this integer transform. There
is also no additional receiving matrix product in a runtime selection rule.

Known common-power-of-two removal trims redundant low bits independently per
coordinate/window/K group. A strong floating baseline receives exactly the same
producer codes, transforms them in FP32, and packs their exact dyadic lattice
within symmetric32639. This codec canonicalizes signed zero and rejects
unsupported ranges; it does not preserve arbitrary FP32 bit patterns. In these
48 operators it produces exactly the same normalized codes, exponents, work,
group integer outputs and final outputs as the integer-normalization route.

All controls share the same prepared post-transform W8 codes/scales. Comparisons
also include ordinary linear8 and fixed-large32639 activation quantizers after
the floating transform, the earlier subgroup-alignment/POT8 requantizer, and a
validation-only floating route. The last uses binary64 dots and has no ordinary
INT8 matrix-service count; it is not an accuracy bound for different grids.

## All results

Two captured SANA DC-AE inputs each cover24 operators with16 sampled regions
per operator. Relative L2 pools squared errors and reference energy. These are
frozen-operator results, not full-decoder images or held-out task scores.

| Source route | Relative L2, input0 /1 | Actual modeled matrix vectors, input0 /1 |
|---|---:|---:|
| Exact integer B, untrimmed | 0.017036 /0.016482 | 184044 /189394 |
| Exact integer B, common-factor trim | 0.017036 /0.016482 | 172771 /177542 |
| FP32 B, exact dyadic packing | 0.017036 /0.016482 | 172771 /177542 |
| FP32 B, linear8 quantization | 0.021639 /0.020621 | 110912 /110912 |
| FP32 B, linear32639 quantization | 0.017037 /0.016482 | 221824 /221824 |
| Earlier subgroup alignment and POT8 requantization | 0.027112 /0.026526 | 110912 /110912 |
| Same-code floating validation | 0.017036 /0.016482 | Not an INT8 execution |

The three exact routes and floating validation have byte-identical final
outputs on every operator. Trimming cuts modeled vectors versus untrimmed
execution, but exact floating packing obtains the same benefit. The fixed-large
quantizer forces near-full use of high parts; comparing only against it would
overstate an integer-transform advantage. Linear8 is also stronger numerically
than the earlier POT8 requantizer and must not be omitted.

The [original-source strong post32639 control](2026-12-05-one-sided-post-precision.md)
has relative L2 about0.012295/0.011662. The additional producer POT8 quantization
therefore has a real quality cost. The present experiment does not show that
this representation is the best quality/work point, nor that it saves energy.

Any remaining integer-path advantage concerns transforms, conversion, observer
logic and resident representations. These need explicit frontend cost and
finite source/weight/result lifetimes. Exact float packing may inherit source
scale information; an unnecessarily expensive standalone bit scan is not a
mandatory floating baseline. Common-factor reduction/shift/tag logic, zero-part
row delivery and array refill/drain are not free. Both paths can use the same
compact producer storage. Patch-local allocated payloads include repeated
regions and padding and cannot be called whole-tensor unique traffic.

INT8 K256/N128 is a modeled proposed execution contract. Width is not target
throughput; output service cadence, SRAM ports, energy and any optical noise
are not measured. Known BFP/integer Winograd and quantize-before-expansion
hardware remain prior art; combining these ingredients alone is not novelty.

## Verification and reproduction

Native source3b2bb381 generated the original four-case report. Expanded
source65e180b2 generated all seven cases and rechecked every original case and
saved statistic. The first expanded attempt at sourcee20a2588 failed before
saving an operator because of report-variable shadowing; its evidence remains
in the [capsule](statistics/2026-12-05-producer-exact-winograd/README.md).

Independent source41e8a9b3 reconstructs producer scales/codes, common-K alignment,
integer transforms, GCD-based normalization, numeric frexp exact packing,
requantization, all products, work and output metrics. It imports no producer
encoder, alignment/transform graph, lattice codec or executor. Earlier independent
post-transform/metric audit helpers and the declared FP32 matrix association are
shared. It checks212336640 integer values,31653888 FP32 output values and336
quality records. Nineteen production/replay tests and four audit tests pass.

Native expanded RSS is914068KiB and audit883444KiB under sequential bounded CPU
execution. CPU duration is not hardware time. No new model was downloaded and
full encoded model/output arrays were not duplicated.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_producer_exact_winograd.py \
  --post results/one-sided-post-precision-20261205/report.json \
  --output results/producer-exact-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_producer_exact_winograd.py \
  --post results/one-sided-post-precision-20261205/report.json \
  --previous results/producer-exact-winograd-20261205/report.json \
  --output results/producer-exact-expanded-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_producer_exact_winograd.py \
  --source results/producer-exact-expanded-replay/report.json \
  --output results/producer-exact-audit-replay
```

The optional previous report is restored from the capsule before regression
replay. Existing hash-bound parent reports/captures and cached checkpoint are
required. The first command creates the current seven-case campaign; the
archived historical four-case report must be restored for the second command.
