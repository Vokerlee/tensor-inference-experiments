# Scale-profile moment bounds and retained state

For a normalization certificate based on a weighted absolute-deviation fit,
aggregate reciprocal scale ratios into fixed disjoint buckets. Retain the
mass and first moment in each bucket. The largest fitting objective compatible
with this state uses the two bucket endpoints. The smallest uses the two
permitted ratios bracketing the retained mean, or one ratio if the mean itself
is permitted. Both preserve the same moments and attain their bounds for
every fit parameter. This permits certified acceptance, certified rejection of
the fitting condition, or an explicitly ambiguous decision. Rejection of the
condition leaves other ways of certifying the actual receiver open.

The audit independently checked eight profiles, 19 moment vertices and
54 fit-parameter representatives. It checked the native-ratio constraint
on the lower bound and rejected four altered certificates. In a separate
construction, two exact dyadic partial histories give the same decoded sum
`(2, 4)` and one-bucket moments `(3, 6)`. Their normalized squared errors are
zero and `2/5`, on opposite sides of the common budget `1/4`. Thus even the
complete decoded sum does not resolve that summary collision.

The retained LTX projection records establish the K=4096 and K=16384 shapes,
partial-product fingerprints, and prefix error statistics. Those fields do
not include the scale/norm pairs needed to estimate certificate acceptance
on the actual projections. The archive is reused for this conditional
capacity calculation only. For M256, 32 N128 contexts, K256, FP16 partial
state and 2 MiB of RESULT storage, the calculation gives:

| K and layout | Metadata at M256 | Capacity in M rows with partial state |
| --- | ---: | ---: |
| K4096, one 6-byte record per partial | 768 KiB | 186 |
| K16384, one 6-byte record per partial | 3 MiB | 102 |
| Four 8-byte moment buckets | 256 KiB | 227 |
| Eight 8-byte moment buckets | 512 KiB | 204 |

This capacity excludes alignment, queues and other live buffers. Moment
accumulation, outward arithmetic, array/vector bandwidth and fallback have
not been priced. The full M256 FP16 state itself exactly fills 2 MiB in this
schedule, so placing any of these descriptors there changes feasible M.

The [verification record](index.json) binds the source and retained records to
the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49677420682).
