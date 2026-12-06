# Current-range affine8 narrows the adaptive precision accuracy margin

Dynamic zero-point8 improves all48 frozen operators over symmetric A8. The
adaptive A9/S8 point still has about13%/11% lower pooled output error, with more
correction work. Free floating offsets improve the aggregate while degrading
seven individual layers per input. The stronger baseline therefore matters,
and neither a smaller source error nor a better aggregate establishes a safe
layer policy, complete-network quality or hardware efficiency.

## Two established baselines with distinct contracts

Both observe the current original-source FP32 F2 coefficients independently for
each plane/row/K256 group. No activation calibration or fitted layer parameters
are used. Prepared W8 codes/scales, ordered K accumulation, FP32 inverse and bias
are identical to the earlier controls.

Free-offset8 reuses `producer_affine_quant.py`: observe the actual minimum and
maximum, round a containing scale upward to normal FP32, encode the shifted
range into256 levels and retain an FP32 offset. Constant rows use code0 and
their exact original offset. This range need not contain zero, and an arbitrary
float offset does not generally preserve internal source zeros exactly.

Zero-point8 includes zero in the observed range and uses a containing FP32
scale with255 intervals. Its stored signed I8 code is
`q = clip(round(x/step) + z, 0, 255) - 128`, with rounded/clipped zero point z.
Reconstruction is `step * (q + c)`, where `c = 128 - z`. All-zero ranges use
step1, z128 and code0, avoiding a dense −128 row that would merely cancel an
offset. Measured endpoint clipping is30/31 source values per input and is saved.

Prepared weight column sums require only a static reduction, not another
runtime matrix product. For one group, zero-point8 forms the exact integer
`qW + c*sum(W)`, then casts to FP32 and applies source/W8 scales. Free-offset8
instead forms `FP32(qW)*step + FP32(sum(W))*offset` before the W8 scale.
These are explicit retirement graphs; they are not assumed bit-equivalent to
dequantizing every source element and then multiplying. No extra receiving
product chooses a quantizer.

## Executed frozen-operator comparison

Two existing SANA DC-AE inputs supply24 operators each, with16 sampled source
windows per operator. The three historical controls are actually replayed;
all source groups, integer identities, final outputs, metrics and per-region
errors match their earlier records. Relative L2 below pools output squared
errors/reference energies within one input; it is not image or task quality.

| Policy | Relative L2, input0 / input1 | Array vectors per input | Layers improving over symmetric A8, input0 /1 |
|---|---:|---:|---:|
| Symmetric A8 |0.01839032 /0.01736642|110912|—|
| Full symmetric A9 |0.01405913 /0.01345000|221824|24 /24|
| Adaptive A9/S8 |0.01416474 /0.01387586|110912|24 /24|
| Free-offset8 |0.01630596 /0.01590391|110912|17 /17|
| Zero-point8 |0.01625852 /0.01559745|110912|24 /24|

Free-offset8's worst layer error ratios to symmetric A8 are1.3050/1.2947.
Zero-point8's worst ratios are0.94452/0.91420. Against adaptive A9/S8,
zero-point8 improves only one operator in input0 and none in input1; its worst
ratios are1.28513/1.24149. This preserves an adaptive accuracy/work point, but
does not make the affine comparator irrelevant or establish a new algorithm.
The inputs are development observations, not an unseen quality test set.

## Scalar source error does not determine the operator ordering

Free-offset8 has lower summed ideal coefficient SSE than zero-point8 on23/48
operators, but lower final operator error on only18/48. Eight cases have lower
source SSE and higher output error; three show the reverse ordering.

For example, input1 `up_blocks.0.0.conv` has a source SSE ratio0.99029 but an
output relative-L2 ratio1.03540, free offset divided by zero point. Input0's
same layer has ratios0.98437 and1.01080. Source SSE here uses exact affine
reconstruction in binary64, while final errors include the declared FP32 graph.

These are counterexamples to selecting a policy solely by total coefficient
error. They do not isolate receiving-weight geometry, inverse-transform
weighting, cancellation with W8 error or retirement rounding. Further controlled
comparisons are required before attributing the difference to one mechanism.
All per-row source errors and per-region output errors remain available.

## Correction and metadata obligations

| Affine obligation | Free offset, input0 /1 | Zero point, input0 /1 |
|---|---:|---:|
| Correction vectors |110908 /110912|109061 /109116|
| Padded128-component corrections |14196224 /14196736|13959808 /13966848|
| Reference source headers |311296B /311296B|233472B /233472B|
| Compact logical source headers |311296B /311296B|194560B /194560B|
| Weight-sum reads once per active context |443648B /443648B|443648B /443648B|
| Uncached weight-sum reads per corrected row |28392448B /28393472B|27919616B /27933696B|

The free offset uses two FP32 header values. The zero-point reference keeps an
I16 center plus an FP32 scale; serializing z as U8 reduces the logical header
to five bytes per row. Neither size proves aligned physical transfers.

Prepared sums fit I16 for a general K256 signed-I8 bank and cost padded256B
per N128 panel. The total static padded sum inventory over these24 layer shapes
is552960B, shared between inputs. It is not necessarily resident all at once.
A strong implementation loads the fixed sum once per context, rather than
assuming a repeated SRAM read for every correction. Retaining expanded FP32
sums instead needs512B per live context; local state, access and arithmetic
still cost resources. The uncached figure is retained as a distinct alternative.

Free-offset correction needs a scalar-times-vector FP32 operation and addition.
Zero-point correction can use bounded integer arithmetic before FP32 conversion;
the derived center range includes+128. Source observers/encoders, conversions,
correction arithmetic, packing and finite queues are additional. These work and
traffic ledgers cannot be read as target cycles or energy. A source code row
containing only zeros can still require a nonzero offset correction.

## Independent checks and preserved evidence

The [capsule](statistics/2026-12-06-post-affine-controls/index.json) contains two
complete reports,48 compact numerical containers and command/log attachments.
No checkpoint, source-operand or full output copies are added. Headers, range
extrema, clipping, source SSE and per-region output errors include every case.

An independent audit imports neither the new affine encoder nor executor. It
reuses the established free-offset producer encoder and bound old source/W8/
inverse conventions, reconstructs zero points row by row and calculates integer
products through binary64. It checks35,782,656 source values,70,778,880 dot values
and9,043,968 final values, both retirement graphs and all new conditional ledgers.
Historical baseline metadata and per-region records are independently bound.
Eight focused tests include1,048,576 values checked at four scales; all37
affected tests pass. These checks do not reproduce a target circuit or full NN.

Reproduce the archived commands with `probe_post_affine_control.py` and
`audit_post_affine_control.py`, the restored statistics and existing parent
captures/checkpoint. The next controller should use this stronger coarse
baseline and charge its offsets. A live range-symmetry test could reject costly
refinement when asymmetric8 already provides nearly the finer grid resolution;
that coupling remains unimplemented and requires its own accuracy/cost test.
