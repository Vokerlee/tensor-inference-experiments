# A paired final-addend test exposes intermediate FP32 rounding

## Precise question

Can two scalar final-addend observations distinguish a product sum rounded to FP32 before adding C from
one accumulated without that intermediate rounding, while the final sum crosses
the additional-carry boundary? [Accurate Models, v4](https://arxiv.org/html/2512.07004v4),
§4.1.2 footnote 3, explicitly distinguishes this question from ordinary
carry tests. Generic arithmetic probing and format-parametric test generation
are established; this study concerns that particular observation boundary.

All inputs below are constructed. No neural model, weights or new activation
capture is used. The result is a numerical diagnostic, not an energy optimization.

## Why the first controls were insufficient

Eight products 15/8 plus C=15/8 give 16.875. A narrow, fixed-exponent modular
model instead gives 0.875. Explicit FP16/BF16 MMA instructions on RTX 4070
match the exact result in the complete 36-case control family. However, an
ordinary normalized FP32 chain gives the same values. These controls reject
that modular candidate but cannot identify physical carry width or exclude
early normalization. All weak controls remain in the evidence.

## Constructive pair and mathematical distinction

Let S be the exact sum of eight FP16 products, with
`a[0:7] = b[0:8] = 2047/1024` and `a[7] = 2046/1024`. Then
`S = 33519625/1048576`. It lies halfway between FP32 neighbors with spacing
`h = 2^-19`. Let

```text
c0 = 1048579/1048576
c1 = c0 - 2^-21 = 2097157/2097152
F  = S + c0 = 8642051/262144
H  = 2*h = 2^-18
```

Both C values are exactly FP32 representable. One final truncation of the exact
sum gives `(F, F-H)`. Intermediate FP32 rounding of S gives either `S-h/2` or
`S+h/2`. Adding the two C values then gives either
`(F-H/4, F-3H/8)` or `(F+H/4, F+H/8)`. Under any fixed standard final rounding
mode, each of those pairs rounds to equal values. Thus all 16 combinations of
the four standard intermediate/final rounding modes are excluded by the
reference's distinct-value signature.

For this fixed subtotal and positive FP32 addends in [1,2), two queries are
minimal if the intermediate rounding mode is unknown. A single exact result
lies between the results obtained from the two FP32 neighbors of S. Their
distance is smaller than the final output spacing, so at least one early
neighbor with final truncation matches that single result. Exhaustive exact
grid checking covers all 8,388,608 C values: each endpoint alternative matches
6,291,456 values, both match 4,194,304, and neither matches zero. The two chosen
C values require different alternatives, so no one fixed mode explains the
pair. This lower bound does not apply when the mode is already known, may vary
between queries, or a wider intermediate is allowed.

The operands are near two and products near four, so the raw input exponent
sums are zero. The final result exceeds 32. Alignment retaining 24 fractional
bits loses none of these particular product/addend bits. These details matter:
a normalized-product model and a raw two-integer-bit alignment model do not
use interchangeable carry-width conventions.

The exact generator produces separating pairs for modeled fused sizes 8, 16,
32, 64, 128 and 256, rejecting 96 mode pairs. Size 4 has an already representable
subtotal in this construction; size 512 has insufficient C headroom for this
particular modification, and size 1024 cannot reach the carry boundary under
the stated finite-codebook bound. These regimes are preserved rather than
discarded. This does not claim that every possible alternative is impossible.

## Actual instruction evidence

The native test directly emits
`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` in one warp. Eight product
positions are active and the remaining positions are zero. All 128 output
coordinates agree for each input pair and for the all-identical control.

| Case | One final truncation | Early FP32 truncation then final truncation | Observed RTX 4070 |
| --- | ---: | ---: | ---: |
| c0 | 32.9668083190918 | 32.96680450439453 | 32.9668083190918 |
| c1 | 32.96680450439453 | 32.96680450439453 | 32.96680450439453 |

The independent audit reconstructs A, B and C from the exact packed launch
registers using the documented fragment mapping. Its rounding reference imports
neither producer and checks all output words. Repeated public executions match
the original numerical records exactly.

## Meaning and limits

This is a working discriminator for the defined intermediate-FP32 family,
including the unknown fixed rounding-mode combinations. A 25-significand-bit
intermediate can retain this S exactly and also matches the pair. The result
therefore does not uniquely recover physical width, exclude all normalization
schemes, reproduce the authors' complete SMT query or establish A100 behavior
from an Ada card. Larger fused sizes are mathematical results only.

The minimum counts scalar observations, not MMA instructions. A subsequent
[domain-wide precision analysis](2026-12-09-carry-domain-observability.md) proves
the surviving exact-precision ceiling and packs the pair into one MMA.

The experiment establishes discrimination for the stated numerical family.
It measures neither deployment usefulness nor whole-simulator performance.
The [complete evidence and CPU audit](statistics/2026-12-09-normalization-observability/README.md)
retain every control, input register, output word, prediction and resource record.
