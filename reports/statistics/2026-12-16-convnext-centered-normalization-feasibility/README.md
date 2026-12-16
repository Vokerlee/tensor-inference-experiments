# Centering and RMS feasibility on matched carrier states

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49698249979) reuses the fully audited late INT4 carrier families from three frozen ConvNeXtV2 receiving banks. It compares five imposed pre-affine normalization receivers on exactly the same sparse families and dense corner banks. The receivers are uncentered length scaling by RMS, or centered variance normalization over groups of 96, 32, or 8 components. The last condition repeats group size 32 with a larger epsilon. These are imposed receiver contracts on saved vector data. They do not identify the actual GroupNorm placement of ConvNeXtV2.

## Sparse finite families

The 53 cases with a unique output pass. The remaining 19 have 117 reachable ideal INT4 outputs. The metric is componentwise RMS of the pre-affine normalized output difference, aggregated over the complete 96-component output. For RMS limit `1/32`:

| Receiver | Raw output certified | Mask midpoint certified | Some output center certified | Every center excluded |
|---|---:|---:|---:|---:|
| Uncentered, 96 | 0 | 9 | 12 | 7 |
| Centered, 96 | 0 | 9 | 12 | 7 |
| Centered, 32 | 0 | 8 | 8 | 11 |
| Centered, 8 | 0 | 4 | 6 | 13 |
| Centered, 32, larger epsilon | 0 | 8 | 8 | 11 |

The main epsilon is `2^-16`; the larger value is `2^-8`. Centering one group of 96 preserves all feasibility decisions in these samples. Reducing the group size from 96 to 8, under the same centering and epsilon, makes six formerly feasible cases impossible. No formerly impossible case becomes feasible at this budget. At RMS `1/16`, 18 cases remain feasible for every receiver; raw-output certificates vary from 12 to six. The unit-length cosine results from the preceding study are a different metric.

The sparse feasibility search proposes a free center in normalized output space. Exact 48-bit dyadic enclosures with a conservative Euclidean rounding allowance certify the distances. Infeasibility can be established by a separated pair or a weighted-variance lower bound. Pair witnesses suffice in this population. The center is a mathematical output, not a cheap native decoder.

## Dense families and radial control

Dense stress uses one common corner bank per input across all receiver variants. At RMS `1/8`, the three dense cases have uncentered packing sizes 6, 3 and 4, and centered group-size-8 packing sizes 35, 19 and 18. These are lower-bound witnesses for arbitrary extra state. A larger packing from this search does not establish that the exact optimum state difference has the same magnitude. The quarter-occupancy cases and all other tolerances are in the [index](index.json).

The five positive-scale controls verify the predicted maximum radial distortion, while separate shift controls verify exact removal of a common group offset. A shared shift and a shared gain have different invariance conditions under positive epsilon. The audit checks 78 cases over five receivers and rejects four corrupted controls. The preliminary run stopped before numerical execution because the parent digest in the protocol was mistyped. The corrected protocol binds the same named parent archive and the same experiment settings. Both logs are preserved. No result here establishes native timing, energy, or full-network inference quality.
