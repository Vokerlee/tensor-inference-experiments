# Current coordinate-scale sharing: little additional INT8 gating

On retained native SANA decoder sources, sharing a current range across all
Winograd coordinates creates few additional all-zero INT8 vectors while
increasing transformed-source error. This is an unfavorable source diagnostic,
not a receiving-output or full-network quality result.

## Controlled comparison

Use the existing25-layer F2 capture with32 sampled tiles per layer and25-layer
F4 capture with8 tiles per layer. Different sample counts prevent pooling
F2/F4 error totals. All source NPZs are hash checked. The new control pads
channels into K128/K256 groups, computes current linear ranges in FP64 and
uses symmetric4/6/8-bit ties-to-even rounding. Scales are independent per
coordinate, shared across four contiguous coordinates, or shared across every
coordinate of one source tile/K group. Existing recorded group32 numerical
results are not relabeled as these new controls.

AtK256 with INT8:

|Transform|Shared coordinates|Potential zero vectors,%|Relative source RMS|
|---|---:|---:|---:|
|F2|1|14.5833|0.01112|
|F2|4|14.5833|0.02076|
|F2|16|14.5883|0.03958|
|F4|1|10.1852|0.01077|
|F4|4|10.1852|0.01950|
|F4|36|10.2831|0.05211|

The extra zero-vector fraction is only0.0050 percentage points for F2 and
0.0979 for F4 when every coordinate shares a scale. Relative transformed-source
RMS grows about3.56× and4.84×. Sharing four coordinates adds no INT8 zero
vectors in either sampled set. INT6/INT4 gain more potential zeros but incur
substantially larger source error; every result remains in the archive.

## Cost and interpretation

Current per-coordinate maxima already identify exact-zero vectors. Under one
scale per nonzero coordinate/group, its largest value remains a nonzero code;
individual zero elements do not eliminate an entire dense matrix primitive.
Shared scales can change this property, but they discard small coordinates.
The retained max-only audit checks the RNE half-step condition independently
for all900 records. It does not certify network output error.

With logical INT8 codes and FP32 scales, independent K256 groups use260bytes.
Sharing four scales changes1040bytes to1028, a1.154% saving before alignment,
tags, source reads or output traffic. That saving alone does not justify a
larger range barrier and greater error. Across all F2/F4 coordinates, one
row/K group's shared range can require16KiB/36KiB of retained FP32 source
values atK256, rather than one1KiB coordinate. This is a declared barrier
footprint; another stream, replay or producer format has different costs.

Block-floating grouping and Winograd combinations are established controls,
including [Wong et al.](https://doi.org/10.1109/ISVLSI51109.2021.00048), whose
available institutional abstracts do not specify this particular grouping.
No novelty is attributed to a shared scale. Reject this tested simple version
as a primary INT8 gating mechanism; revisit only with a materially different
source distribution or a complete quality/cost benefit. Unweighted source RMS
omits receiving weights, inverse sensitivity and cross-coordinate error terms.

## Evidence

[Complete statistics and verification](statistics/2026-12-04-crossplane-scale-control/README.md)
preserve900 records,36 summaries, original source hashes, public-source replay
and the independent range-only zero counts. Three directed tests cover new
zero vectors with introduced error, identical planes and invalid/zero inputs.
No model download, GPU execution or full modified inference was required.
