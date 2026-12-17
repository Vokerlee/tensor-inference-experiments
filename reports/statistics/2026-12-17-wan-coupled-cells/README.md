# Code-stable reflections across shared BF16 residual streams

This replay uses the same six captured Wan windows, W8 filters, two
convolution paths and four activation encodings as the
[finite permutation study](../2026-12-17-packet-permutation-orbit).
For each of 48 matched cases it tests one observer group per packet
and the four word-balanced groups. Its diagnostic vector receiver
is the contrast of two independently RMS-normalized convolution
outputs. Code preparation and the reference retain the original
source lattice and fixed learned weights.

## A larger same-message family

Apply the same four-lane orthogonal reflection to each residual
stream within a group. Its normal has two entries +1 and two
entries -1. This preserves all stream sums and all cross-products
of residuals for that group. The resulting raw source is the fixed
decoded value plus the new residual. In temporal Winograd the
transformed values map back through the exact inverse temporal
input transform first. The replay verifies exact native BF16
representability, the same coordinatewise codes and packet scales,
and the same raw and transformed extrema. It independently rebuilds
the transformed inputs after search and verifies every original
group sum and residual Gram entry on a common integer lattice.
The per-case evidence includes the changed raw lane indices and
both integer values with their BF16 unit exponent.

The constrained move can change the input values without permuting
their original tuples. The two candidate preactivations and the
candidate normalized output stay fixed, because all decoded
activation values stay fixed in their original positions.
Permutations and coupled in-cell moves therefore test distinct
ways in which an early observation can leave the reference
undetermined.

## What the finite search establishes

Across the 96 case/layout pairs, the search proposes 3,838,752
four-lane moves. Of those, 363 pass the lattice and cell checks,
and 200 are accepted because they increase the actual diagnostic
relative error. There are changed inputs in 58 pairs. With
implicit im2col and INT8, operator call 63 moves from 4.022%
to 4.310% relative error with the same codes, extrema, group
sums and Gram. With temporal Winograd and E4M3FN, call 60 moves
from 5.712% to 5.725%. The search finds no crossing at 1/8,
1/16, 1/32, or 1/64. Neither the sampled move order nor the
choice of normals exhausts all valid in-cell inputs.

A separate local calculation views the residuals as real variables,
without requiring a move to respect cell walls or BF16.
Let A be the source gradient of the diagnostic relative-risk
numerator at the fixed candidate. Center A and E within each
movable group, then write their lane matrices as A_c and E_c.
The derivative along a shared infinitesimal skew-symmetric
rotation has maximum magnitude equal to the Frobenius norm
of the skew part of A_c E_c^T, for unit generator Frobenius
norm. The code evaluates that norm using the small stream
Grams and a trace identity. Its value is positive in all 96
case/layout pairs for the 1/8 objective. The lattice search
and this continuous diagnostic address different feasible sets.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50079031551)
checks 157 algebra controls and 48 matched cases. All three
successful runs agree on overlapping results within binary64
tolerance. The [index](index.json) binds the frozen inputs,
logs and records. From the repository root with the pinned
NumPy dependency and SciPy 1.18.1, run
~~~
OPENBLAS_NUM_THREADS=1 python scripts/audit_wan_coupled_cells.py \
    --output results/wan-coupled-cells
~~~
