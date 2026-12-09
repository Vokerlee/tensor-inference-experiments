# Exact scale absorption does not remove the early INT8 tradeoff

Already full-range early INT8 cannot generally absorb distinct local scales
into one INT8 vector without rounding. The exact oracle saves no partial
products beyond equal-scale runs in the tested sources. A cheaper POT-compatible
storage control has a different error/scale tradeoff rather than identical
semantics to arbitrary linear scales.

## Compared contracts

The oracle preserves the **real encoded coefficients** `scale * integer_code`
for every receiving weight vector. It computes the smallest possible integer
peak under an unrestricted exact common scalar, using exact dyadic arithmetic.
This is an offline diagnostic, not an inexpensive hardware controller. A positive
result still does not establish a representable binary32 scalar or bit identity
for separately rounded dequantization, scaled partial sums and final retirement.

[VS-Quant](https://arxiv.org/pdf/2102.04503v1), Section 5, already implements
scaled short products with an accumulation collector. Those partials need not
leave an accelerator through its external result interface. [Integer-Exact
Microscaling](https://arxiv.org/html/2611.00486v2), Section 3, already reserves
integer lane headroom for local scale multipliers. These are strong existing
mechanisms; this experiment tests free rewriting of already full-range codes.

The exact contiguous partition is one restricted alternative: each segment has
one scalar and fits symmetric INT8. An unmodified single-scale K256 command can
execute a segment using the same full RHS bank and zeros in other LHS lanes.
That construction pays full input/output transactions per segment. The segment
count does not bound native local-scale hardware, arbitrary reordering, local
pre-return aggregation, approximate recoding or weight-specific coincidences.

## Complete frozen-source gate

The 48 operators contain 159,232 query groups, of which 156,158 are nonzero.
Both policies use the same source atoms, complete valid convolution windows
and actual K tails as the earlier late-query study.

| Source policy | Nonzero groups fitting one exact INT8 vector | Distinct-scale admissions | Minimum contiguous parts |
|---|---:|---:|---:|
| Linear current-max INT8 | 144,498 | 0 | 170,655 |
| Containing POT INT8 | 154,286 | 0 | 158,653 |

For both policies the exact partition count equals the active-scale-run count.
The source-dependent GCD oracle therefore improves none of these rows beyond
merging equal scales. Constructed positive cases verify that unequal scales
can merge when actual integer codes have suitable common factors.

There are 11,660 nonzero linear groups requiring more than eight bits for one
exact common-quantum representation. Most require 26–35 bits. The 1,872 failing
POT groups require 9–11 bits. These are properties of the specified real encoded
vectors and free common scalar, not universal bounds on quantization formats.

## The established nine-bit control matters

Reuse the existing packed eight-bit-plus-continuation codec with two-byte BF16
maximum headers. It reproduces all 40,255,488 direct late POT scalar queries.
Plain early POT INT8 without its continuation changes 19,610 codes when recoded.
The codec is an established repository component; it is not newly introduced here.

| Late reference or source storage | Summed source SSE | Logical source bytes |
|---|---:|---:|
| Linear late INT8 through eleven-bit window | 12,738,874.58 | 13,925,376 |
| POT late INT8 through nine-bit continuation | 28,122,603.77 | 11,409,408 |
| Early independent POT INT8 | 27,865,427.35 | 10,151,424 |

Late POT source SSE is 2.2076 times linear SSE, while the eleven-bit source
stores 22.05% more than the nine-bit control. This is a fixed-source frontier,
not a task-quality ratio or a reason to require arbitrary linear scales in all
networks. Headers and continuation bytes are included; alignment, bank reads,
control, reuse and source writes still need a physical implementation comparison.

## What this rules out, and what it leaves

Free exact scale absorption of the current full-range early INT8 codes is a weak
lead on these sources. Do not spend another campaign tuning its GCD detector.
Useful alternatives must explicitly pay for a changed codebook/headroom budget,
approximate recoding, supported local-scale accumulation, or retaining enough
source information for the eventual quantizer. The result does not reject those
directions or establish a novel main method.

Per-value logical-bit savings do not include read granularity or control.
Physical comparisons need actual word/burst counts and equally optimized
comparators. No additional receiving product is evaluated by this source-only
diagnostic.

The native FP8 path is distinct from arbitrary INT8. K256 integer execution is
a proposal; the 256-byte input and 128 FP32 outputs are unchanged. No target
cycles, energy or complete-model quality are inferred from these CPU diagnostics.

The [complete evidence and independent audit](statistics/2026-12-09-exact-local-scales/README.md)
retain every source query and the corrected memory-order audit failure.
