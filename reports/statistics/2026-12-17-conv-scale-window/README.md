# Scale windows and inverse placement in hardware convolution

This replay compares power-of-two scale descriptors for implicit im2col
and spatial Winograd \(F(2,3)\) with the same captured BF16 sources and
the same filters. It asks how a bound on the exponent spread affects the
result of the convolution, the signed width of its linear receiver, and
the placement of that receiver around the 128-lane FP32 interface. The
[relative sign study](../2026-12-17-conv-relative-sign-ranges) supplies
the 32 source groups from LTX and SANA and the same synthetic filters.
Each group has 256 channels and four active output lanes. The experiment
uses INT4 or INT8 activations with the same fixed signed weight codes
that fit INT8. The two formulations agree on the exact wide spatial
reference.

## Scale constraint and metadata

For each coordinate packet let `h[j]` be its minimum covering exponent
and let `H = max(h)`. If the window has exponent span at most `d`,
then `e[j] = max(h[j], H-d)` is the componentwise finest feasible
scale vector. Every feasible vector has maximum at least `H`, hence
minimum at least `H-d`. We compare spans 0, 1, 2 and 3. A complementary
two-bit plan uses the raw-source peak's exponent as its fixed floor
instead of the floor from `H`. Each plan uses nearest-even activation
rounding and covers every value in its packet. Exact and magnitude-only
Winograd observers use the same packet plans and supply different
range bounds. The exact observer needs the transformed peaks, while
the magnitude-only observer bounds them directly on the source.

The descriptor uses signed nine-bit exponents. The one-scale plan
uses a header for the tile. The span-one window sends one extra bit
per packet, and the span-two and span-three windows send two. The
independent plan keeps its original headers by taking the shorter of
explicit headers and base plus two-bit deltas. One delta code denotes
a full exponent escape. One selector bit denotes the chosen
representation. Descriptors are packed continuously and byte-aligned
per tile. The byte counts exclude observer service, pipeline state
and packet transport alignment. Deriving a window from the full
set of packet bounds can require retaining those bounds or seeing them
before the first packet is published.

## Exact local and external receiving paths

An integer dot `p[j]` with physical exponent `t[j]` enters a linear
receiver with signed coefficient `a[j]`. Align its support to the
minimum participating exponent `t0`. If `B[j]` bounds the magnitude
of its integer dot, a signed accumulator covering
`sum(abs(a[j]) * B[j] * 2^(t[j]-t0))` suffices for every prefix of the
sum. The replay compares an observed maximum over flattened sums, a
bound from encoded activation peaks and compiled weight L1 norms, and
an advance declaration that substitutes the full code limit
for each activation peak. Fan-wise alignment can use different minima
for different inverse supports. The synthetic Winograd weight codes
share one normalization exponent, so the activation spread determines
the combined spread here. With independently scaled weights each
dot's exponent includes its weight exponent as well.

For local placement, the exact aligned spatial sum converts to FP32
once. For external placement, each scaled dot returns as FP32 and the
spatial arithmetic rounds after each addition in a fixed order. The
Winograd inverse uses a horizontal pass followed by a vertical pass.
The im2col external reduction sums nine K256 partials per spatial
position. Local placement sends four 128-lane FP32 vectors per group.
External placement sends 16 such vectors for Winograd and 36 for
im2col. These are boundary counts under the declared placement, before
pricing the actual local inverse, accumulator, bank or result service.

## Results

The table gives INT8 activation results, with exact packet peaks unless
specified. Relative RMS is pooled after ReLU and disjoint horizontal
differences. The admission column counts groups within a 1/32 relative
RMS budget at that same receiver. Metadata includes the independent
plan's selector. The last column is the maximum advance declared
signed width under fan-wise alignment for the Winograd inverse.

| Format | Metadata bytes per group, mean | Relative RMS | Groups within 1/32, of 32 | Inverse width |
| --- | ---: | ---: | ---: | ---: |
| im2col, independent | 11 | 3.972% | 15 | — |
| Winograd, independent | 6.75 | 3.511% | 18 | 26 bits |
| Winograd, shared | 2 | 8.678% | 11 | 22 bits |
| Winograd, raw-source floor | 6 | 4.176% | 15 | 23 bits |
| Winograd, span one | 4 | 5.110% | 12 | 23 bits |
| Winograd, span two | 6 | 3.983% | 18 | 24 bits |
| Winograd, span three | 6 | 3.398% | 18 | 25 bits |
| Winograd, span three with magnitude-only bounds | 6 | 9.520% | 7 | 24 bits |

The two-bit span-three plan saves 24 descriptor bytes across all 32
groups versus losslessly recoded independent scales. It tightens the
advance width from 26 to 25 signed bits and has lower pooled error at
the stated vector receiver. Its spatial error increases from 2.514%
to 2.590%. The span-two plan saves another bit of declared width with
the same descriptor size. For these fixed weight codes, the width
with span three leaves at most 24 magnitude bits in the signed
register. This suffices for exact FP32 accumulation on the declared
lattice when the scaled values are in range. The magnitude-only
observer keeps the metadata benefit and weakens receiving accuracy.

With INT4 activations, the independent and span-three Winograd modes
give 42.799% and 46.066% relative RMS at the vector receiver. The
im2col comparison gives 57.663%. One of the 32 independent Winograd
groups and zero span-three or im2col groups pass the 1/32 receiver
budget. These outcomes use synthetic filters and a diagnostic receiver.

The two FP32 placements agree at every compared output on the captures
for both activation formats. The largest observed Winograd width is 17
signed bits. A separate legal-dot witness isolates the placement effect.
Three scaled partials are 16,000,000, 1,000,001 and -16,000,000, with
exponent span two. Their unscaled dots fit in 22 magnitude bits and
each scaled partial fits exactly in FP32. The remote inverse rounds
17,000,001 to 17,000,000 at the first addition and returns 1,000,000.
The local integer inverse returns 1,000,001. The witness verifies the
receiver arithmetic alone. The shared captures supply the paired
finite-input comparison.

## Evidence

The [source run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49945539601),
[window sweep](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49945733384)
and [final verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49946099832)
agree exactly on their shared outcomes. The final replay records 26
outcomes per group and checks 1,875 width and codec cases plus the
placement witness. Independent mode reproduces the parent experiment's
exact spatial error and reference energies. The [archive index](index.json)
binds all 18 source blobs, the parent evidence hash, and the hosted logs.
