# Current INT8 F4: complete decoder quality and resource costs

The known quadratic F4 construction now has exact identity tests, an explicit
K256/N128 integer receiver, a hash-bound replay of all48 exploratory operators
and a complete current-input decoder run. It substantially improves on classic
F4/INT8, but remains a quality/resource tradeoff against the previous F2 path.
Neither the transform identity nor ordinary per-coordinate quantization is new.

## Explicit computation

The construction uses CRT factors x, x-1, x+1 and x²+1, plus the infinity
pseudo-point. A local three-product real realization gives seven1D coordinates
and49 two-dimensional products per4x4 output region. All coefficients are dyadic;
the weight and inverse coefficients are0 or±1. Exact Fraction tests check all72
1D bilinear basis identities, and independent2D integer convolution checks the
separable spatial identity.

Both classic36-coordinate and quadratic49-coordinate F4 encode current source
rows per coordinate/K256 group. Static weights have a prepared per-output scale.
Each native CPU INT8 dot is converted to FP32, multiplied by source scale then
weight scale, accumulated across K, and passed through the declared inverse.
Ordinary INT8 products obey the exact integer-to-FP32 bound; no extra matrix
product selects a runtime mode. K256/INT8 is a proposed mode, distinct from an
existing FP8 interface.

The receiver retains all coordinate FP32 sums before inverse transformation.
At16 regions/N128, quadratic coordinate-plus-spatial state is532,480 bytes;
its inverse intermediate is another229,376 bytes. Source transforms, encoded
source, prepared weights and numerical product workspace are separate. Reported
INT8 payload and actual INT32 NumPy encoding workspace have distinct counters.
This is not a six-plane physical SRAM schedule.

The software reference scales and adds all coordinate rows, including known
zeros, to reproduce the exploratory FP32 graph exactly. Its software scalar
work is recorded separately from the supported-row scale count. No unimplemented
zero-pruned epilogue is credited as measured work.

## Frozen and complete-network gates

Every output word, reference metric, regional SSE, array count and valid-MAC
count matches the historical48-operator screen on the same captured inputs.
The historical statistic file is hash-bound and retained as reference evidence;
the new clean-source implementation independently reproduces those outputs.
Quadratic F4 improves frozen SSE on47 of48 operators: aggregate relative L2 is
0.018118 versus0.021971 for classic F4. Both the unfavorable operator and all
regional statistics are retained.

The complete run reuses the central4x4 latent crop and128px output, with the
same24 selected dense3x3 layers:99.9014% of recorded dense3x3 MACs only. Two
native repeats reproduce the historical reference. Every policy sees its own
propagated inputs. The earlier ordinary/local F2 pair still has identical final
uint32 words, all24 layer inputs/outputs and641 current-grid records.

| Path | Image PSNR, dB | Raw maximum error | Array vectors | Fixed returns | Valid MACs, billion |
|---|---:|---:|---:|---:|---:|
| BF16 classic F4 | 50.8544 | 0.06640625 | 811,040 | 811,040 | 13.2845 |
| INT8 classic F4 | 42.4651 | 0.15234375 | 516,256 | 516,256 | 13.2845 |
| INT8 quadratic F4 | 49.6809 | 0.0625 | 676,104 | 676,104 | 17.2108 |
| INT8 F2, local aggregate | 50.3047 | 0.087890625 | 892,928 | 696,192 | 22.8023 |

Quadratic F4 gains7.22dB over classic F4/INT8. Against the local F2 path it uses
24.28% fewer array vectors,24.52% fewer valid MACs and2.89% fewer fixed returns.
Its PSNR is0.62dB lower, while its maximum error is smaller. These metrics do not
establish quality dominance or application acceptance across a dataset.

Current range observations fall from116,656,128 values for F2 to89,314,848 for
quadratic F4. However, the recorded all-row dequantization graph uses191,170,560
scalar multiplies versus148,520,960 for the shared-scale F2 inverse. Transform,
scale and range work cannot be inferred from array-vector reduction alone.

## Hardware accounting and strong comparison boundaries

Independent header checks validate complete region/K/N coverage, actual
source/weight support, array/return counts, useful MAC/LHS/weight payloads,
context counts and coordinate/spatial state. Negative tests reject missing or
invented evidence, including confusing K128 with K256. The scoped regression
passes912 tests with two existing dependency warnings.

Conditional cohort weight programming is1.09684GB for quadratic F4 versus
0.36386GB for local F2, a3.01x ratio. This assumes reuse only within each recorded
cohort of at most16 common regions and excludes scale metadata. It is not model
weight storage, an optimal global context schedule or a result for another memory
budget. Larger legal cohorts, persistence, placement and fused/streamed inverse
variants must be compared before pricing energy.

For equal INT8 widths, quadratic F4's logical two-operand byte uses also fall
24.52%, but these are mathematical uses rather than physical SRAM/NoC transfers.
The remaining costs include source encoding, transform graphs, scales, metadata,
spatial/coordinate accesses, finite queues, banks and weight-context changes.
No total energy or chip latency is measured; CPU duration is not target time.

The direct separable graph has195 input additions per channel/region versus192
for classic F4, and154 inverse additions per output/region versus140. Quadratic
input dyadic constants still require operations; the inverse has no non-unit
constant products. These counts precede stronger CSE/fusion and are not an
optimal hardware implementation or proof that linear transforms are free.

Higher-degree polynomial transforms are established by
[Barabasz and Gregg](https://arxiv.org/html/1905.05233v2). A stronger required
comparison is [Meng and Brothers](https://arxiv.org/html/1901.01965v1): conjugate
reuse gives46 real products for complex F4. That is not automatically an exact
replacement for an independently requantized49-coordinate policy. Quantization
can break the linear relationships used by reuse; coherent encoding, range
headroom and a matched quality comparison must be specified. This report does
not claim that49 products are minimal or that their absence from one hardware
implementation establishes novelty.

## Evidence and entry points

[Eight statistical payloads](statistics/2026-12-08-quadratic-f4) retain frozen
and full replays/current headers, independent resource comparisons, the earlier
statistic reference and bounded host resources. No new models or output-array
archives are added. All model runs use3GiB/no-swap/2CPU and live host-space guards.

`probe_f4_integer_receiver.py` replays the frozen operators; its optional
`--historical` argument checks the retained original statistic reference.
The complete driver accepts `int8-classic-f4` and `int8-quadratic-f4` alongside
BF16 and earlier integer controls. `audit_bf16_control_headers.py` now handles
both declared operand widths, and `compare_bf16_resource_controls.py` preserves
their separate event/quality tradeoffs. Existing pinned input/checkpoint
prerequisites remain unchanged; restore archived report/header paths for
commands that need them.
