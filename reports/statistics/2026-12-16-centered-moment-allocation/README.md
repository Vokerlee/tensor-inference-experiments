# Precision allocation before a centered normalization receiver

An imposed pre-affine LayerNorm receives signed matrix outputs from two
sources. The LTX cases use 24 archived rows from decoder call 0, at two
resolutions. The ConvNeXtV2 cases reconstruct 12 complete N96/K384 learned
matrix outputs from three archived weight banks and captured input rows,
rounding the decoded-weight dot product to binary32 before the receiver.
The LayerNorm contract is imposed in both cases. In particular, the traced
LTX call uses RMS in its original graph. The experiments use centered real
normalization with epsilon `2^-16` and an absolute coordinate tolerance of
1/4, 1/8, or 1/16 after normalization. The final panel stays exact.

## Exact and causal comparisons

The finite menu consists of signed covering-scale INT4, E4M3FN and exact
payloads. An extended menu adds INT4 with a panel offset restoring the exact
original sum. The offset uses an eight-byte field on a row-tight exact dyadic
lattice followed by the panel's common power-of-two refinement. The mode still
changes the second moment in general. Once global original and selected
moments are fixed, every output discrepancy is an affine function of the
paired original and decoded scalar. Thus an exact offline feasibility check
only needs the vertices of each candidate panel's planar convex hull. The
winning full assignment is rechecked on every original coordinate.

A streaming mode observes first and second moments of the two prefixes and
the minimum and maximum residual. The exact suffix has a common mean and
centered variance contribution on both paths. At fixed suffix mean its
within-suffix variance adds the same nonnegative term to both denominators
and draws their ratio toward one. Bounding the scale ratio for every suffix
therefore reduces to checking two quadratics in the unknown suffix mean
for global nonnegativity. The scale bound and a bound on the centered residual
give a sufficient output check. Keeping the next panel exact restricts the
previously certified suffix family.

Two diagnostic controllers receive the exact suffix's original sum, squared
sum, minimum and maximum early. One uses the same split between a scale
bound and a centered-residual bound. The other evaluates the exact error on
all retained candidate hulls and on the two extrema of the exact suffix.
Both greedily protect exact continuation. Comparing them isolates the effect
of the certificate at the same information boundary. They assume the
lookahead is supplied. The replay counts minimally serialized scalar
payloads for the suffix summaries and peak paired-point payload for the hull
state, excluding framing and geometry computation. The retained-activation
bytes count each chosen representation with its header, excluding the common
exact tail. The experiment does not map descriptor operations to a native
pipeline or measure energy and network quality.

## Results

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49898529699)
checks 39,086 constructed mask, coordinate and suffix comparisons. It
then verifies 108 captured source/tolerance cases using pointwise exact
arithmetic at each selected output. For LTX the hull uses 4,289 vertices
for 86,016 paired panel coordinates per tolerance. For ConvNeXtV2 it uses
1,192 vertices for 3,840 paired coordinates per tolerance. These are counts
of inputs to feasibility checks. The experiment does not charge constructing
and retaining the geometry as equivalent to storing those vertices alone.

At absolute tolerance 1/8:

| Source | Exact storage | Causal, unseen suffix | Early suffix, interval guard | Early suffix, exact hull | Offline optimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTX, 24 rows | 1,792 B | 1,792 B | 1,538 B | 1,284 B | 1,284 B |
| ConvNeXtV2, 12 rows | 320 B | 273 B | 132 B | 85 B | 85 B |

These are median activation payloads. At the same tolerance, the early
suffix control transmits a median of 171 bytes of scalar summaries on LTX
and 140 on ConvNeXtV2. The exact hull retains a median peak of 240 and 253
bytes of paired-point state, respectively. It reaches the offline byte cost on
22 of 24 LTX rows and 11 of 12 ConvNeXtV2 rows. Thus both descriptor
availability and certificate precision explain a gap in this setup. The hull
controller's retained state and the timing of the required summaries matter
when comparing physical implementation costs.

At tolerance 1/4, the early suffix and exact hull on ConvNeXtV2 reduce the
payload median from 132 to 53 bytes, with a median 140 bytes of supplied
summary traffic. At tolerance 1/16, the median causal payload remains exact
for both sources. The mean-restoring mode improves the offline optimum for
two LTX rows at tolerance 1/4, by 56 and 112 bytes. It changes no causal
choice on the captured cases. The weak zero-suffix policy passes on all
captured cases and differs from the causal selection on one ConvNeXtV2
row. The constructed test verifies that checking the scale ratio at one
suffix mean is insufficient for the general scale contract.

The [archive index](index.json) binds all three hosted logs and the final
capsule. The first run exposed an offset range error from inheriting an
unnecessarily fine lattice. The successful runs use a tighter exact
row-specific grid and preserve the original values. The last run also adds
the two early-suffix controls and reproduces all previous baseline cases.
