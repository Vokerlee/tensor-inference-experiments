# Integer microfactors improve a live low-bit source component

A power-of-two K256 anchor with small integer G32 factors lowers complete-model
logit error versus the stronger direct linear5 control on two 100-input sets,
while using about 5% fewer proposed source-layout bytes. It retains one INT8
receiving product per K256 group and requires no activation calibration.
This supports a source-format component, not a final novel algorithm or an
established accelerator energy improvement.

## Rule and established context

For current source maximum A, choose the smallest binary beta with A<=120beta.
Within each G32 microgroup, let A_g be its maximum magnitude. The default rule
rounds A_g/(12beta) to the nearest even integer and clamps the factor m to 1..10.
A containing alternative rounds this ratio upward. Values are rounded directly
by E2M1 midpoint comparisons to doubled codes z in
{0,±1,±2,±3,±4,±6,±8,±12}. The represented source is beta*m*z, so q=m*z fits
signed8 with magnitude at most120. One INT8 dot consumes these expanded codes.

The factor alternatives were fixed before neural network data. At constant
source 121, beta 2 and containing factor 6 reconstruct 144, whereas nearest factor 5
reconstructs 120. This numerical counterexample motivated the second rule;
network labels do not choose factors, thresholds or modes. The admitted normal
FP32 grid is explicit; unsupported extreme domains reject without an implicit
unpriced fallback. Inputs in this experiment are actual FP32 activations, not
a separately validated BF16 network trajectory.

Scale absorption is established. [Kang et al.](https://arxiv.org/html/2611.00486v2)
implements prepared integer-exact weight formats;
[VS-Quant](https://arxiv.org/abs/2102.04503) already supplies live activation
maxima and two-level integer scales, and
[HBQ](https://arxiv.org/html/2609.00450v1) already combines hierarchical scales
with online hardware quantization. The application, numeric restrictions and
controller costs require comparison; the representation identity is not a
new contribution.

## Actual network results

Both MLP projections change in 36 layers, representing 93.40745% of mathematical
matrix/convolution MACs in the cached ConvNeXtV2 model. Original 224px
preprocessing,1000-class head, fixed W8 and ordered K256 retirement match the
[preceding controls](2026-12-06-microscale-source-controls.md). The two 100-image
sets are disjoint but reused exploratory inputs. The 10-image pilot overlaps
the first set. No population accuracy conclusion follows from these counts.

| Case | First100 correct / native agreement | First100 logit L2 | Second100 correct / native agreement | Second100 logit L2 |
|---|---:|---:|---:|---:|
| Native | 79 /100 | 0 | 83 /100 | 0 |
| Direct linear5, FP32 step | 80 /96 | 0.213081 | 82 /95 | 0.204153 |
| Integer FP4, nearest microfactor | 79 /95 | 0.182219 | 84 /97 | 0.178656 |
| Integer FP4, containing microfactor | 81 /91 | 0.214489 | 83 /97 | 0.201105 |

Nearest factors reduce mean logit L2 by 14.48% and 12.49% relative to linear5.
The source inventory is564274200B per 100 inputs versus594175666B/594050367B
for linear5, reductions5.03%/5.01%. Nearest gains two and loses three correct
answers against linear5 on the first set; it gains three and loses one on the
second. Lower aggregate logit error therefore does not guarantee every
prediction. Containing factors prevent clipping but do not consistently improve
mean error over linear5. The pilot has the same mean-error ordering.

## Costs and useful negative findings

Each 100-input run has 1072512000 logical source values, 33516000 valid G32
microgroups and 5394900 K256 row/group products. Both rules have no overflow
fallback and use one source encoding visit per value. All cases perform the
same 416179814400 mathematical MACs in selected layers. Actual integer arithmetic
still uses expanded INT8; storing four-bit codes does not narrow its MACs or
partial-sum wires.

The proposed layout stores four-bit codes, four-bit factors per G32 and the
same I16 base header used by previous POT controls. No extra saving is claimed
by shrinking only this format's header. Range collection precedes encoding.
A binary exponent/mantissa comparison selects beta; factors need four binary
search comparisons each and values three comparisons each. This yields
3217536000 logical value comparisons and 134064000 factor comparisons per 100;
padded reference counts are larger and retained separately. Thresholds for all
246 admitted base exponents, ten factors and seven midpoints are exactly normal
BF16 values. CPU binary64 normalization is a semantic oracle, not proposed
hardware binary64 arithmetic. A160-byte table expands codes/factors to INT8;
ROM bandwidth, broadcasting, retention and decoding are additional costs.

Nearest factors clip the microgroup maximum in about 48.35% of valid groups;
this is controlled maximum-rounding, not a rare-outlier mechanism. About49% of
its factors are1,2,4,8. Fully zero microgroups account for only 0.0127%/0.0140%,
so whole-G32 zero gating is weak on these executions. Differences between rules'
later hidden inputs prevent causal claims from their zero-count difference.

Linear5 instead carries an FP32 source scale and performs2077286400 valid
output-step multiplications per 100 inputs, or 2182656000 under padded128-output
inventory. Both alternatives require complete physical dataflow accounting.
Source inventories are not emitted packets or traffic, and CPU runtime is not
array runtime or energy. A possible short-dot core with local factor scaling
is not implemented or credited here.

## Evidence and interpretation

All 89 affected tests pass, including direct midpoint/adjacent-value checks,
integer bounds, K tails, exact receiving INT64 controls, containing-versus-nearest
counterexamples and corrupted-inventory rejection. Artifact audits reconstruct
28016640 W8 codes per campaign, verify historical source blobs and all recorded
metrics, and reproduce 30000 common pilot logits exactly. Parent inputs, W8,
checkpoint and native outputs match. These audits do not independently replay
every hidden activation. The [2.85MB evidence capsule](statistics/2026-12-06-integer-microscale-vision/README.md)
preserves all reports, outputs, counters, logs and matched-control identities.

The component passes this complete-network feasibility gate. Broader claims
require other source distributions, receiving/task quality and a charged physical
implementation; generic online hierarchical quantization is already established.
