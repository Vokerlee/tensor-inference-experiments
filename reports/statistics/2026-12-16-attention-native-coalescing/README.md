# Exact coalescing of selected low-bit attention probabilities

The [selective precision replay](../2026-12-16-attention-selective-precision/README.md)
counts logical probability values admitted at four bits. This
study holds those K64 choices and their decoded values fixed.
It asks how many 256-byte LHS packets the selected blocks
need when each packet has a single power-of-two scale.
It reuses the saved DINOv3 probability rows, both rounding
methods, the ordered and joint signed selectors, and both
receiver tolerances. It only counts packets for the selected
blocks. The unchanged-probability path and its traffic are
outside the packet count.

The U4 control uses a hypothetical native 4-bit path with
space for eight K64 blocks. The E4M3FN control uses four
K64 blocks per packet. Both reproduce exactly the same
already rounded probabilities. Re-encoding a U4 result in
E4M3FN under another scale here preserves its value.
It does not recompute the rounding from the original
probability. The study does not assume a hardware mixed
format for the unchanged captured FP32 values.

## What restricts a shared packet

Each nonzero dyadic value has an interval of possible
power-of-two scales in either format. Intersect the intervals
over the block to get its exact scale domain. An all-zero
block leaves the domain unrestricted. All packings respect
the native logical capacity of the selected format.

- **Original contiguous** keeps the original per-block scale
  and only combines consecutive selected blocks with the
  same scale. Zero blocks can adopt the common scale.
- **Exact contiguous** may choose any scale common to
  the adjacent blocks while leaving their values unchanged.
- **Exact gather** may select nonconsecutive blocks, with
  the matching value rows paired to them. It is an optimistic
  packet minimum that omits gathering and value traffic.
- **Capacity only** ignores scale compatibility and gaps.

The native codebook auditor independently enumerates the
representable mantissas and exponents, checks every packed
block and certifies the packet minima. It includes the
finite E4M3FN upper endpoint and subnormal values.

## The wider code can reduce the packet count

For joint signed selection, nearest-even rounding and tolerance
1/64 of the input scale, the selected 427 blocks contain
24,555 positions across 48 captured query rows.

| Transport format | Original contiguous | Exact contiguous | Exact gather | Capacity only |
| --- | ---: | ---: | ---: | ---: |
| U4 (hypothetical) | 228 | 228 | 183 | 80 |
| E4M3FN | 253 | 157 | 128 | 128 |

With the original scales held fixed, the U4 path uses fewer
packets than E4M3FN. Once a packet may be exactly rebased,
E4M3FN uses fewer packets in every matched aggregate setting,
including with contiguous order. Its larger scale domains
outweigh the smaller number of blocks per packet in this
capture. Gathered E4M3FN achieves the capacity-only minimum
in every tested aggregate. The result is a count of modeled
LHS packets for frozen selections, with no measured device
or claim of unchanged cost on the value side.

## Can the scale be moved into a shared value block?

The study also checks whether selected probability blocks
can use one scale per query row while rescaling each
corresponding value block by one shared factor across
queries. A fixed per-block exponent must decompose into a
row and a block term. A nonzero alternating sum along a
query–block cycle makes that impossible. With exact
re-encoding there is an interval of allowed exponents
per edge. Difference-constraint potentials certify feasible
rows and blocks. A positive cycle certifies an incompatible
set of scale ranges.

In the matched main setting, keeping the original scales
admits the row/block factorization in four of twelve head
groups. With E4M3FN re-encoding, 11 admit one scale per row
with unchanged value scales. Allowing shared value scale
exponents with magnitude at most eight does not recover the last group in
that setting. The shared shifts do recover single groups in
other settings. This is an algebraic reuse check. It leaves
value format representability, scaling cost and accumulation
headroom to the hardware contract, and only tests the stronger
one-scale-per-row choice.

The [successful hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49832299738)
verifies 192 settings and independent packing and scale
witnesses. The initial workflow stopped before replay
because of an operand construction error. The corrected
source is frozen in the [archive index](index.json).
