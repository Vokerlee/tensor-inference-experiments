# Joint convolution messages, exact source moments and their release times

This replay starts from 12 Wan temporal windows and the trained W8
filters and E4M3 activation encodings of the [joint-cell audit](../2026-12-18-wan-joint-temporal-cells).
Two adjacent temporal convolutions share source frames. Their candidate
views are packed implicit im2col and temporal Winograd. The diagnostic
receiver subtracts the two outputs after independent RMSNorm. The wide
reference uses the original direct K128 BF16-source recurrence. Both
encoded candidates and the reference retain the finite arithmetic of
the joint-cell experiment.

## Exact source moments still leave different legal paths

For two native lanes in one observation group, apply opposite source
changes `delta` and `-delta`. Intersect the two lanes' raw quantizer
cells and their respective transformed cells, including pinned extrema.
The legal offset grid in each raw coordinate keeps both lane values
representable as BF16. The same transform applied to the two offsets
makes their Winograd changes opposite. These edits preserve each raw
and transformed stream sum. Changes restricted to a shared residual
orthant also preserve each stream's sum of absolute residuals.

For three equally spaced lanes, changes with factors `(1, -2, 1)`
preserve both the ordinary sum and the position-weighted sum. The
same argument holds after the temporal transform. Within each family,
the replay verifies the code and scale of each packet, plus the
relevant moment equalities, on both lowerings. It searches disjoint
two-lane groups or three-lane stencils, with exact finite inner solves
and finite end-to-end evaluation. The choice of groups and directions
restricts the witness search.

| Preserved in both views | Grain | Regions with different admissible menus at 1/16 | Regions with opposite singleton menus | Regions with both a low-path input and a fallback input |
| --- | ---: | ---: | ---: | ---: |
| Exact sum | 256 | 6 | 1 | 4 |
| Exact sum | 32 | 6 | 1 | 4 |
| Exact sum and absolute residual sum | 256 | 1 | 0 | 1 |
| Exact sum and position-weighted sum | 256 | 1 | 0 | 1 |
| Exact sum and position-weighted sum | 32 | 0 | 0 | 0 |

For archived call 63, pair 0, the captured input admits Winograd at
1/16 and the 32-value sum-preserving alternative admits only im2col.
Their complete codes, packet scales and exact sums in both views
coincide. A selector with that message cannot always choose a valid
low path in this case. In call 60, pair 0, separate alternatives
preserving sum plus absolute residual sum or sum plus positional
moment change the outcome from Winograd to fallback. Each stronger
observation is tested on its own family.

## Bit cost and first possible release

The archived inputs and generated variants give 723 distinct
sources counted within region. Of these, 502 admit at least one
low path at 1/16. The finite table groups the inputs by the source
descriptors released so far, granting the joint code message to
the selector from the start. A group counts as resolved when
every one of its members admits a shared low path. This tests the
information content of the samples. Further feasible inputs can
make a group ambiguous again.

The source calendar supplies 128 native BF16 scalars per tick,
for 72 ticks per region. A descriptor can be exported once its
last contributing value arrives. The table assumes ideal local
reduction and immediate transfer. The frame-major calendar visits
all packets in a frame before the next frame. The packet-major
calendar visits the four frames for one packet region before the
next. Bit counts are the median across regions for exact fields
with the declared dyadic lattice and per-packet peak. Each pair
of columns gives resolved inputs and cumulative payload bits
under the frame-major calendar.

| Raw source descriptor | Tick 36 resolved / bits | Tick 72 resolved / bits |
| --- | ---: | ---: |
| Sign of sum, grain 32 | 45 / 288 | 50 / 576 |
| Exact sum, grain 256 | 314 / 399.5 | 316 / 797.5 |
| Exact sum, grain 32 | 416 / 2,884 | 428 / 5,756 |
| Alternating signed sum, grain 32 | 502 / 2,884 | 502 / 5,756 |
| Exact sum and position-weighted sum, grain 256 | 486 / 890 | 489 / 1,777 |
| Sum of squares, grain 256 | 502 / 657.5 | 502 / 1,313 |

For the packet-major order, at tick 36 packet energies still resolve
502 inputs with a median 492 bits. Packet sums resolve 307 with
302 bits. Exact sum and position-weighted sum resolve 479 with
674 bits. The two calendars read the same 18,432 B of BF16 data
and reach equal final tables. The local folded observers can share
that pass. Processing the first 36 ticks still requires up to
4,608 square terms for energy; an alternating sum uses signed
adds. A positional sum can use a prefix accumulation and a
parallel chunk merge. The bit counts omit link headers and hardware
costs of reduction, exact exponent alignment, and transmission.
The physical issue commitment can occur before a computed
decision is available. The measurement represents an optimistic
descriptor release and finite-sample sufficiency, independent of
device timing, energy and model-level quality.

The [paired replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50194456807)
and [positional replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50194805918)
agree on the overlapping endpoints and decisions. The
[independent verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50195276014)
reproduces 131,328 group equalities and 2,460 receiving masks on
the archived inputs and 480 endpoint records. It also checks
12,960 release invariants. [Frozen evidence](index.json) contains
the source patches and complete release tables, including the
sample counts for each budget, calendar and observation family.
