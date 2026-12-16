# Exact common-lattice eligibility of archived BF16 activations

The experiment tests whether saved inputs can use a common narrow
integer grid before the [reversible convolution preparation](../2026-12-16-conv-modular-common-state).
It samples real spatial patches of three SANA decoder calls and
four LTX native calls. LTX uses two temporal slices of the saved
Conv3D inputs. For each of up to four saved patches per call, it
tests two 4×4 spatial regions and the first and last 32 channels
where distinct. Channel group partitions are 1, 8 and 32. The
group counts repeat sampled coordinates across partitions and
integer widths. All sampled source words were already BF16-exact.

For each nonzero finite BF16 scalar, the integer exponent of a
power-of-two grid has a closed lower bound from magnitude and a
closed upper bound from exact divisibility. A vertical difference
pair uses the intersection of its two scalar intervals. A sweep
of interval endpoints finds a header maximizing the number of
exact pairs. A second policy checks four candidates, from the
range-covering header through three finer headers. No scalar is
rounded. Negative zero and other noneligible words use raw
storage through the pair escape.

The lossless frame carries one mode byte, a two-byte exponent, a
pair mask and packed B-bit anchors and modular differences, or
two original BF16 words per exception. Raw bypass retains one
mode byte and the unchanged source words. The smaller frame is
kept. Reported bytes include the mask and exponent. The test
archive's length records, physical memory padding and bank/queue
service are outside the frame comparison.

## Groups of 32 channels

| Source | Integer bits | Exact pair coverage | Coverage from four candidates | Whole groups fit | Selected frame reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTX, 80 groups | 8 | 23.79% | 23.23% | 0 | 8.67% |
| LTX | 10 | 54.57% | 53.77% | 0 | 17.10% |
| LTX | 12 | 81.03% | 81.03% | 0 | 16.92% |
| LTX | 16 | 97.91% | 97.91% | 3 | 0% |
| SANA, 40 groups | 8 | 13.80% | 13.61% | 0 | 3.67% |
| SANA | 10 | 55.82% | 55.26% | 0 | 17.56% |
| SANA | 12 | 83.13% | 83.13% | 0 | 17.45% |
| SANA | 16 | 98.14% | 98.14% | 16 | 0% |

Coverage measures the fraction of pairs representable at the
reported header, including groups where raw bypass wins. At 16
bits the native pair payload costs the same as two BF16 words
before metadata, so the byte selector uses raw bypass throughout.
For B8 the best scalar headers would separately admit 43.77% of
LTX values and 31.91% of SANA values. The difference from exact
pair admission matters for a fixed-width subtraction path.
Finer partitions and the complete byte accounts are in the audit.

The four candidates are close in aggregate and can miss individual
groups. On a sampled SANA operator 20 group of eight channels at
B10, interval search admits 38 of 64 pairs at exponent −3. The
four candidates admit nine at exponent −1. The selected frame uses
210 bytes against a 257-byte raw frame. A maximum-coverage policy
and a small observer policy therefore have different worst cases.

## Verification and scope

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49718300389)
reconstructed the intervals from the archived BF16 words, decoded
17,760 selected group/width frames, and checked 154,467 inline
integer differences together with all preserved source words. It
rejects three modified records. The [indexed archive](index.json)
retains the compact logical frames and verification records.

A smaller frame is a storage result under this logical format.
Winograd still requires a mixed-width consumer for escaped pairs
or reconstruction before ordinary execution. The comparison
covers neither its service cost nor the measured cost of choosing
and packing the lattice. It describes these saved source patches
and gives no network-wide quality, latency or energy result.
