# Current affine sources against matched scale baselines

A packed affine4 source nearly matches or improves the source error of
symmetric5 with fewer bytes. It also requires offset processing; this local
comparison does not establish a receiving-output, network or energy advantage.
Producer128 offset detail is not automatically worthwhile: physical256 offsets
have almost the same errors and smaller metadata on these operands.

## Matched numerical controls

Eighteen existing native ConvNeXtV2-Tiny pre-GRN operands contain8,580,096 FP32
values. Each case quantizes these same values, not a different trajectory.
Symmetric4/5/6 use either the smallest containing POT step or an upward FP32
maximum/limit step. Affine4 uses a current minimum and range per128/256 cell,
one common step per physical K256, packed signed residuals and FP32 offsets.
Inactive tail lanes are excluded from ranges. Constant cells preserve their
exact FP32 value using code0 rather than cancelling tiny values against unit8.
Reconstruction uses explicit FP32 multiply/add.

Source relative L2 pools squared reconstruction error and original energy.
Gain-weighted L2 applies original current GRN gain1+gamma*n to both. This is a
fixed-statistic source component, not a receiving Jacobian, matrix-output error,
full ordered GRN error or quality bound. It is not a runtime policy signal.

|Source|Packed B, summed over18 calls|Source relative L2|Gain-weighted source relative L2|
|---|---:|---:|---:|
|pot-s4|4366488|0.292120|0.343843|
|pot-s5|5439000|0.179313|0.215914|
|pot-s6|6511512|0.091961|0.108567|
|linear-s4|4442928|0.238823|0.288521|
|linear-s5|5515440|0.124014|0.146663|
|linear-s6|6587952|0.058380|0.070233|
|pot-affine4-c128|4634616|0.170134|0.209928|
|pot-affine4-c256|4519368|0.170159|0.209965|
|linear-affine4-c128|4711056|0.121999|0.150719|
|linear-affine4-c256|4595808|0.122012|0.150736|

POT affine4/c128 reduces packed source bytes14.79% versus POT symmetric5 and has
slightly smaller source/gain-weighted error. With ordinary FP32 scales,
affine4/c128 has smaller source error than symmetric5 but2.77% larger gained
relative error. Source error alone cannot select the complete numerical path.
C256 offsets are smaller than C128 with nearly identical error in both scale
families. The extra128 granularity has no demonstrated local benefit here.

Bytes include actual packed code arrays, scale headers and affine offsets.
They exclude alignment/directories and physical transaction sizes. Previous
64B-plane-aligned dense counters are a different layout, not a conflicting
measurement. Source-error gates remain preliminary even when packing is real.

## Runtime correction and prior art

A represented source x_ij=s_ig*q_ij+a_ip requires the ordinary grouped matrix
product plus sum_p a_ip*sum_(j in p) W_jn. This is established asymmetric-product
algebra, with dedicated hardware precedent in
[Lin et al., Figures3–5/equations4–6](https://patents.google.com/patent/US20190243610A1/en).
Only the main product is a full matrix multiplication; corrections use
scalar/vector operations and prepared weight sums. Those operations, sum
metadata and source reads are costs. Current modulated/requantized weights
require current sums, not the old static ones. Small MAC fractions do not
establish small VPU latency or energy at the fixed output interface.

[LSQ+](https://arxiv.org/pdf/2004.09576) already motivates offsets for skewed
activations; [HAP](https://www.ece.ualberta.ca/~jhan8/publications/DAC2026_Camera_Ready.pdf)
already implements lossless activation-code narrowing and explicitly schedules
dynamic zero-point correction. Its inspected initial affine intervals are
calibrated. A current-range implementation differs in preparation, not in the
novelty of the correction identity. No calibration, controller or new hardware
claim is established by these local software controls.

## Evidence and implication

All180 actual packed cases, offsets/scales, code histograms/hashes and per-row
error statistics are in the [capsule](statistics/2026-12-05-affine-source-controls/README.md).
The source/packing suite passed19 tests. The scientific job ran offline with
157228KiB peak RSS, bounded CPU and no new weights/downloads.

These controls strengthen the baseline. Before adding an affine receiver mode,
its numerical benefit must justify source readiness, correction and metadata.
An exact code-storage transformation would avoid adding another approximation,
but its eligibility, format and real access costs require a separate check.
