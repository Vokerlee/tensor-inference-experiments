# Source-derived errors across normalized temporal contrasts

This replay applies the [normalized contrast bound](../2026-12-17-ltx-normalized-contrast)
to captured temporal inputs from three Wan decoder convolutions.
Six matched source regions and two convolution lowerings are
tested at INT4, INT8, E2M1 and E4M3FN. The readout is the
difference between two diagnostic channelwise RMS-normalized
vectors. Both routes use the archived decoded W8 filters and
the same unrounded convolution references. This is a declared
graph cut, not an assertion that the full decoder uses this
contrast.

For implicit im2col, each overlapping source plane is encoded
once and its residual enters both convolutions with the
appropriate matrix weight. For temporal Winograd, each transform
plane is encoded once and shared according to the inverse
transform. At the join, the mean and difference of the
two preactivation errors are functions of those same source
residuals. Prepared matrix caps bound each map after coalescing
their shared terms. Runtime numerical inputs to those caps
are source residual norms and a late candidate geometry; they
require no candidate-versus-reference output differences
or additional matrix product. Reference values are used
only in the replay verification and the explicitly labeled
oracle comparison.

| Route and code | Actual passes at 1/16 | Median shared / independent output bound | Same ratio with exact preactivation radii |
|---|---:|---:|---:|
| im2col INT8 | 2 / 6 | 0.973 | 0.671 |
| im2col E4M3FN | 0 / 6 | 1.000 | 0.699 |
| Winograd INT8 | 4 / 6 | 0.661 | 0.412 |
| Winograd E4M3FN | 4 / 6 | 0.689 | 0.325 |

At 1/8 all six Winograd E4M3FN regions pass in observed
arithmetic. The source-derived bound certifies none, even
with the correlated graph. Its differential preactivation
radius is 22.4 times the actual norm at the median. INT4
and E2M1 yield no actual passes at 1/8 for either route.
The former gap calls for a better observation or enclosure.
The latter calls for an improved numerical implementation
on the tested data. This contrast uses binary64 after
prepared fixed-weight arithmetic and does not model native
device accumulation or timing.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50068498033)
checks all 48 matched format/route outputs and their
source-derived radii. Its [archive index](index.json)
preserves every input/source identity and the matched
successful replays. Model downloads and device execution
are outside this experiment.
