# Whole-network precision placement across a spatial normalization barrier

Early source8 remains a conditional storage/work tradeoff after full modified
network execution, not a demonstrated energy improvement. Its local receiver
advantage did not predict the best whole-network logits. A shape-only hybrid
reduces current weight preparation while keeping the same maximum retained
source as early8, but hardware scheduling is unpriced.

## Network and arithmetic

ConvNeXtV2-Tiny uses eighteen GRN->fc2 pairs. The cached checkpoint and100 reused
Imagenette validation inputs have recorded identities/preprocessing. Only these
pairs change; surrounding operators stay FP32. Each invocation recomputes
original current-input statistics on its actual new trajectory. Actual integer
products, static W8 and beta handling follow the
[local comparison](2026-12-04-grn-gain-placement.md). Gain placement itself is
established in [StyleGAN2 AppendixB](https://arxiv.org/html/1912.04958v2).

Post6/8 preserve original norms across BF16 retention and directly quantize the
ordered GRN result. Early8-a retains original-source POT8, scales by the current
gain and requantizes activations. Early8-w instead actually prepares/requantizes
current gained W8. Both use the fixed beta projection through original W8.
Shape-hybrid4 selects early8-w if M>=4*N and post8 otherwise. The threshold was
specified before the cohort and uses shape, not labels: a scalar-work proxy,
not an area/energy optimum or calibrated controller.

Selected fc2 operations account for 2,080,899,072 of 4,455,531,264 mathematical
matrix/convolution MACs/image (46.704%). This is not an energy fraction. No
rows/MACs are removed; low widths still execute the declared byte/INT32 oracle.
Current weight preparation is not free.

## Paired100-image outcomes

Relative L2 pools full logit errors versus native. Retained B/image sums the
eighteen declared sources before the barrier; maximum B is one source only.
Neither is peak whole-network memory or physical transferred bytes. Native
retention0 means no changed-pair record, not zero network memory.

|Case|Correct /100|Native agreement /100|Relative logit L2|Retained B/image|Maximum source B|Current weight values prepared/image|
|---|---:|---:|---:|---:|---:|---:|
|native|80|100|0.000000|0|0|0|
|weights8|81|99|0.012400|34320384|4816896|0|
|paired-float|81|99|0.012400|34320384|4816896|0|
|bf16-post6|84|94|0.120447|17160192|2408448|0|
|bf16-post8|80|100|0.028408|17160192|2408448|0|
|early8-a|82|96|0.043949|8660928|1216768|0|
|early8-w|82|96|0.041536|8660928|1216768|12939264|
|shape-hybrid4|82|96|0.036594|11793216|1216768|552960|

Early8-a/w and the hybrid each change four predictions: two incorrect become
correct, two incorrect change to different incorrect classes, and zero correct
predictions are lost. Post6 corrects four and changes two other wrong classes;
its larger logit error coexists with the highest correct count. This reused
bounded sample does not establish population improvement or a quality budget.
The 20-image pilot is included within 100: common logits and 2,160 receiver records
are byte-identical. It is not an independent holdout.

Native local pooled receiver error favored early8-w 0.009207 over post8 0.010095;
whole-network logit L2 favors post8. References and trajectories differ, so this
is not a formal monotonicity counterexample. It shows why isolated receiver
error cannot replace full propagation and task evaluation. Equal prediction
counts also hide different logit errors.

## Strong storage and preparation controls

On the actual post8 trajectory the sequential lossless BF16 exponent codec plus
producer-plane index averages 13,459,321.55B/image, with largest source 1,931,141B.
Early8's8,660,928B sum is 35.65% smaller than this stronger alternative, not 2x
smaller; its maximum is about 37% smaller. This is a count of retained BF16
values, not another executed trajectory or a hardware test.

The hybrid uses early8-w at six early operators and post8 at twelve late ones.
Its current weight preparation drops 95.73%, from 12,939,264 to 552,960 values/image.
Retained sum is 11,793,216B/image. Lossless BF16 only on late post8 sources would
give 10,428,380.02B/image without changing their values. That count-only layout
was not an additional timed model/codec. No whole-model RAM claim follows.

Producer order, final K-group range readiness and global statistics are separate
barriers. A whole-tensor encoder hides pending partial panels. Source data
repeat across output panels. Weight preparation can destroy static reuse;
postnorm encoding can fuse with consumption without an obligatory materialized
tensor. Compatible lifetimes, bank ports, lanes and full input/output cost are
needed before an energy claim.

## Verification and evidence

All 12,600 changed receiver invocations in the 100 run replay independently through
their surrounding network. Replay imports neither producer codec/weight helpers
nor its Torch integer oracle; it rebuilds current statistics, codes, rescaling,
outputs and final logits. Native restoration is byte-checked. Two single-image
smokes bind the original native capture and local receivers. All gains, hashes,
weight diagnostics, logits/labels, receiver statistics, traces and logs are in
the [capsule](statistics/2026-12-05-grn-paired-inference/README.md).
Independent numerical replay does not validate hardware PPA.

Known affine identities, current modulation and continuation arithmetic are not
novel claims. The next gate is causal source representation against equally
strong producer orders and lossless/source-format controls, while preserving
the tested numerical path.
