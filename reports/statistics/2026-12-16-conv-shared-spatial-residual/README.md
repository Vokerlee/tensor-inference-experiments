# Shared spatial residuals after rounding in convolution lowerings

This experiment replays all fixed prefixes in the [continuous
prepared-range stress test](../2026-12-16-conv-relu-box-limit).
The same SANA and LTX activation slices, synthetic original
filters, covering power-of-two INT4/INT8 rounding, common receiving
ReLU, budgets, and K128/K256 issue model apply. The spatial range
certificate uses 32-channel groups for each original kernel tap
and five joint reference/residual support directions.

For Winograd F(2,3) let the prepared activation be
`U = Bᵀ X B`, with spatial patch `X). If a prefix adds
prepared residual `E`, the exact correction to the spatial patch
is `P E Pᵀ / 4`, where `P Bᵀ = 2 I`. The two contractions of
the original weights with the reference and the spatial correction
are therefore the same reference and error supplied to the
receiving ReLU. This identity allows aggregation before applying
absolute values to uncertain original coefficients shared by
different transform planes. It assumes exact weight preparation,
matrix products, accumulation and inverse. It applies to any
selected subset of the 16 prepared blocks in the tile.

The direct im2col control checks that its prepared tap ranges
are exactly four times the original ranges in the chosen integer
units, so its original-range certificate equals its previous
five-direction bound. Its windows still keep separate residual
copies. A single shared spatial patch could reproduce every
lowered input only if each pixel/channel has identical residuals
in every window copy.

## Results

| Winograd comparison across 1,024 path, receiver and tolerance settings | Settings |
| --- | ---: |
| Spatial range allows a larger prefix than continuous prepared range | 54 |
| Continuous prepared range allows a larger prefix | 234 |
| Tie | 736 |
| Gap remains to actual realized prefix after accepting either certificate | 803 |

Accepting a prefix whenever either certificate passes recovers
120 narrow issues across the repeated settings relative to the
continuous prepared model. This total does not count distinct
hardware operations in an end-to-end inference. In the largest
witness, the SANA positive-filter INT8 case
`["SANA/8", 1, 0, 2, 2, 0, 256]` with the ordinary ReLU and
tolerance 1/32 admits 7 of 16 narrow blocks with the prepared-range
method and 14 with the spatial bound. The realized tolerance
allows all 16. These admissions correspond to 25, 18 and 16
modeled issues, respectively.

At INT8 and ordinary ReLU with tolerance 1/64:

| Path | Continuous prepared | Spatial | Either certificate | Realized |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 3,806 | 3,806 | 3,806 | 2,516 |
| Winograd F(2,3) | 1,758 | 1,750 | 1,739 | 1,052 |

The table sums 64 matched cases. With local K sums and an external
inverse, im2col uses fewer counted interface bytes in 14 of the
pairs under the prepared-range certificate and 13 when either
certificate is used. Physical observer costs, bank service, timing,
weight residency and neural task accuracy are outside these counts.

Of 4,736 direct prefix states, 3,476 have different residuals at
copies of at least one source pixel. All fully rounded direct tiles
have equal copies under this specific scale rule and C256 tap
alignment. This is a property of the archived prefix family.
A direct control that makes one shared decision per source pixel
would give a different set of candidate schedules.

## Verification and service assumptions

The verifier reconstructs the spatial residual by solving the
activation transform in each axis, checks 576 plane/site/tap basis
identities, independently computes reference/residual support from
positive and negative masses, and reproduces all prefix decisions.
A complete 4×4 integer replay can apply the two separable passes
in 32 additions or subtractions and 16 shifts per source channel.
This count excludes scale alignment, reductions, comparing candidate
prefixes, and storing or streaming residuals. The observer retains
the original ranges in the spatial certificate. An observer
implementing both certificates also needs the prepared ranges.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49725382064)
audited 256 archived path cases. The [archive index](index.json)
pins the frozen sources, case evidence, numerical results and
original compressed job log.
