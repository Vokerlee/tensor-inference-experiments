# Admission of 4-bit and 8-bit probability operands before the value product

The experiment reuses [archived DINOv3 probability and value arrays](../2026-12-04-attention-mass-transfer/README.md)
from one image at two resolutions. It selects calls 0, 5 and 11,
heads 0 and 4, and all four saved query rows per head.
Each setting therefore has 48 rows and all 64 receiver
coordinates per row. The probabilities are the stored post-softmax
FP32 values. Values stay at their captured FP32 precision.
Reference products and rounding errors use exact dyadic arithmetic.
The evaluation covers the value product only.

## What is observable before the product

Round each key tile of probabilities nearest-even to unsigned
four-bit or eight-bit codes with its smallest safe power-of-two
step. This does not modify softmax. For residual \(e=\hat p-p\),
the receiving error in output coordinate \(j\) is
\(\sum_i e_i v_{ij}\).

The range certificate combines the positive and negative error
masses with the minimum and maximum of each value coordinate.
The moment certificate intersects that range interval with another
interval centered at the signed error mass times the mean value,
with radius from the centered error and value energies. It sums
the signed interval endpoints across groups before comparing with
the allowance, preserving cancellation between group means.
The tolerance is \((\sum_i p_i)\max_{ij}|v_{ij}|/k\) for the
stated \(k\). The scale is available from the input sums and
ranges, so the guard never reads the exact receiving output.

The two split controls use the same number of groups within each
key tile. Position splitting takes the first and second halves.
Pivot splitting selects the value coordinate of greatest tile
variance and splits the positions at its median, with key order
for tie breaking. Its one-bit tag can be shared across query rows.
Value summaries are available only after reading the corresponding
values. Preparing the tag needs the pivot selection and a median,
and matching error masses to tags requires additional counters or
staging. Both split controls keep the probability scales and key
issue order unchanged.

## Guaranteed and realized admissions

Each entry is a count out of 48 captured query rows. Guaranteed
admissions require a bound on all 64 output coordinates.

| Key tile and probability width | \(k\) | Whole-row range | Tile range | Tile moments | Position split | Pivot split | Realized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64, 8 bit | 64 | 41 | 47 | 48 | 48 | 48 | 48 |
| 64, 8 bit | 128 | 20 | 32 | 46 | 46 | 47 | 48 |
| 64, 8 bit | 256 | 16 | 17 | 27 | 29 | 30 | 48 |
| 256, 8 bit | 64 | 25 | 28 | 40 | 40 | 42 | 48 |
| 256, 8 bit | 128 | 18 | 18 | 27 | 28 | 27 | 48 |
| 256, 8 bit | 256 | 16 | 16 | 18 | 19 | 19 | 44 |
| 64, 4 bit | 64 | 16 | 16 | 16 | 16 | 16 | 38 |
| 256, 4 bit | 64 | 16 | 16 | 16 | 16 | 16 | 27 |

Across widths, code budgets and rows, pivot splitting gives a
strictly smaller worst-coordinate bound than the positional split
in 106 cases and a larger bound in 22. Most of those changes do
not alter a decision at the tested thresholds. At \(k=128\) and
a K256 tile, the positional split even certifies one more row.
The practical positive result here is the gain from centered
moments for eight-bit probabilities. The tagged split gives
few additional admissions, and none of the tested refinements
recover the missed four-bit opportunities.

The finite witness in the archive uses a probability row
\((32,9,9,7,7)/64\), subject to the same four-bit preparation.
Two permutations of the same scalar values have identical
separate moments and extrema. Their value-product errors are
respectively \(4/64\) and zero. One sign tag per key suffices
to recover the exact scalar error from the two tagged masses.
The fixture isolates the loss of information about the alignment
between probability errors and receiving values.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49827046813)
reconstructs the probability codes, all 12,288 receiving error
coordinates, the input-derived tests, and all five enclosures.
The [archive index](index.json) binds the replay and its
previously preserved captures. These results price no observer
circuit, accumulator implementation, or measured hardware time
and apply to local attention output, without a model-task
accuracy claim.
