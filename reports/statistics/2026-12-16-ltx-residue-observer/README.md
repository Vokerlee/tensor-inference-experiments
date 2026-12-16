# BF16 residue observers for post-SiLU storage

Reuse the 320 archived LTX vectors, three affine fixtures, derivative
strata and post-SiLU admissions from the
[measured decoder control](../2026-12-16-ltx-silu-retention). Test a
signed bitfield residue and small upper-square tables as substitutes
for reconstructing both candidate code vectors. The exact original
RMS energy and per-panel covering binary scale are the same as before.
Inputs are native BF16 words, and no claim covers raw FP32 accumulators,
clipping, target rounding, actual modulation or chip timing.

## Observers

For BF16 input `sign * m * 2^e`, the needed E4M3FN grid is the
coarser of the source-binade four-bit significand grid and the scaled
minimum subnormal grid. Under coverage their nearest candidates
agree with the finite codebook, including ties and the top endpoint.
For INT4, use the covering binary grid directly. The signed residue
comes from the masked-off significand suffix, the midpoint comparison
and the retained index parity. At shift nine or more, the decoded
numerator is zero and the residue is the negated source. For the
SiLU bound, the larger affine argument follows from the source
and the sign of the gain-weighted residue.

For residue magnitude `d` in BF16 significand units, conservatively
encode its square as `ceil(d / 2^k)^2 * 2^(2k)`, where
`k = max(0, bit_length(d) - B)`. A table with `2^B + 1` entries
supports this bound. The five-entry and nine-entry controls use
`B=2` and `B=3`. The latter represents every normal FP8 residue
magnitude 0 through 8 exactly. The estimator still needs exponent
alignment, derivative weighting, reductions and format control.
Software operation counts do not validate their hardware service.

## Evidence

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49709468209)
compares 320 archived residue traces and 28,116 finite targeted
codebook cases, including signed inputs, subnormals, midpoint ties,
carry and the finite E4M3FN upper endpoint. The exact bit-residue
observer reproduces every prior prefix-policy format choice. Each
archived retained output panel is checked against a separate direct
codebook reconstruction. The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49709265088)
stopped at an archive-label unpacking error in the audit. Its producer
records are byte-identical to the successful rerun. Both logs remain.

Of 286,671 nonzero candidate FP8 lanes, the subnormal grid is tighter
than the natural significand grid at 930 lanes (0.32%). The actual
nearest-even output differs from unbounded-exponent rounding at 589
lanes. A header-independent exact FP8 observer for all lanes therefore
requires an exception mechanism. The count is retrospective. It does
not itself identify which lanes are safe before the covering scale
arrives. The nine-entry table raises the charge at only 319 FP8 lanes,
versus 245,149 INT4 lanes. The latter is a count of individual error
bounds, not a count of format decision changes.

Mean delayed-payload bytes at absolute RMS 1/32 after the modeled SiLU:

| Affine fixture | Exact residue | Five entries | Nine entries |
| --- | ---: | ---: | ---: |
| Identity | 777.16 | 820.10 | 792.96 |
| Shift -1/2 | 759.16 | 804.51 | 773.56 |
| Periodic gains and shifts | 1,130.39 | 1,172.28 | 1,132.19 |

For call 0, the nine-entry observer keeps the exact residue's payload
for every identity and periodic-fixture vector at that tolerance.
Across both calls the peaks with nine entries and the exact observer
are equal for all three fixtures at 1/32. The grouped affine model is
imposed, and these results preserve its prior certified local budget;
they do not validate full LTX modulation or a physical buffer schedule.
