# Live FP4 scale folding works, but direct linear5 is a stronger control

Current activation microgroups can often be folded exactly into a single
INT8 K256 operand, preserving one receiving product per group. On100 existing
ConvNeXtV2 inputs, containing-POT E2M1/G32 with direct8 fallback gives lower
logit error than uniform-POT5. Standard direct linear5 with FP32 source scales
is nevertheless more accurate on these metrics and has a smaller proposed
source layout. No target energy advantage is established for either format.

## Compared source contracts

Both MLP projections change in actual forward execution:36 layers representing
93.40745% of mathematical matrix/convolution MACs. Checkpoint, native224px
preprocessing, original1000-class head, fixed W8, inputs and integer receiving
graph match the [preceding experiment](2026-12-06-lowbit-extension-vision.md).
There is no training or activation calibration. The ten pilot images are
contained in the existing100-image set, not a second untouched dataset.

The E2M1 reference reuses the engine's ties-to-even codebook with an explicit
smallest containing binary step per G32 or G256. It is an experimental scaling
rule, not the complete OCP MXFP4/NVFP4 recipe. Doubled E2M1 values are integers
z in {0,±1,±2,±3,±4,±6,±8,±12}, with an adjusted binary exponent e.

For G32, each K256 group contains up to eight microgroups. The controller
chooses the minimum active exponent E and checks whether every shifted code
`z * 2**(e−E)` fits signed8. Zero microgroups do not constrain E. Accepted rows
preserve every represented FP4 value exactly. Rejected rows are re-encoded as
direct POT8 from the held original source; no extra receiving product chooses
the mode. This is a fixed-anchor guard, not a proof that no other exact anchor
could fit. Source retention, metadata and decoder work remain necessary.

Scale absorption is established arithmetic; see
[Kang et al., version2](https://arxiv.org/html/2611.00486v2), which implements
prepared-weight integer-exact formats. Its weight-row eligibility does not
predict live activation eligibility. This experiment evaluates a source-side
application and does not claim the representation identity as a new result.

The stronger linear5 control uses containing FP32 steps from the current K256
maximum and direct rounding of original values. It includes a four-byte step
header and explicit output-step multiplication. It does not derive coarse
codes from a previously rounded fine integer. All activation cases perform
the same bounded CPU INT8/INT32 products with fixed W8, then W-step scaling,
source scaling, ordered K-group addition and bias. POT and nonbinary source
scaling remain distinct declared operations. Per-G32 FP32 accumulation is not
silently substituted for the one-product graph.

## Complete100-input results

The first five control outputs match the earlier same-input experiment exactly:
500000 logits here and50000 in the pilot. The separately executed linear5 run
also matches native logits, checkpoint, inputs and W8 descriptors. Every
wrapper restores original weights and native output bytes after execution.

| Source case | Correct | Native agreement | Logit relative L2 | Proposed source layout B |
|---|---:|---:|---:|---:|
| Native | 79 | 100 | 0 | — |
| W8-only, native FP32 Linear | 80 | 99 | 0.017253 | — |
| Uniform-POT8 | 81 | 98 | 0.033458 | 1083301800 |
| Uniform-POT6 | 80 | 94 | 0.145395 | 815173800 |
| Uniform-POT5, LOW4/extension | 78 | 93 | 0.314042 | 567806070 |
| E2M1/POT/G256 | 74 | 88 | 0.451426 | 547045800 |
| E2M1/POT/G32, fallback8 | 79 | 94 | 0.234833 | 603223325 |
| Direct linear5, FP32 step | 80 | 96 | 0.213081 | 594175666 |

The pilot shows the same mean-error ordering:0.433016 for F4G256,0.222006
for F4G32/fallback8,0.298636 for POT5 and0.192832 for linear5. G32 improves
the100-input mean logit error about25.2% versus POT5 but requires6.24% more
layout bytes. Relative to linear5 it has about10.2% larger logit error and
1.52% more bytes. Linear5 gains two and loses one correct answer relative to
F4G32 on the100 inputs. These small correctness counts are not population
accuracy evidence, and mean error does not determine individual decisions.

## Where folding succeeds and what it costs

F4G32 accepts5058901 of5394900 active K groups (93.77%). The335999 fallback
groups require85152608 extra original-source encoding visits, increasing total
visits from1072512000 to1157664608. Every policy still uses5394900 integer
row/group products and416179814400 mathematical MACs in selected layers.
The prototype does not execute eight matrix passes for a failed fold.

Almost all failures occur in contraction projections (`fc2`):335986 of3822000
groups, versus13 of1572900 expansion (`fc1`) groups. Source-range heterogeneity
therefore differs markedly between the two projection directions. This is a
property of this capture, not an offline per-layer rule used by the controller.

Proposed FP4 layouts retain packed four-bit codes, an anchor and microgroup
shifts; fallback stores dense8. Linear5 uses the same LOW4/extension opportunity
as POT5, with a larger scale header. Sizes sum representations across calls;
no packets are emitted, and neither actual traffic nor reduced256-byte frame
counts are established. FP4 modes still expand into an INT8 receiver, so source
bit count alone does not narrow its multipliers or internal partial sums.

Conversely, linear5 needs2077286400 valid output-step multiplications over100
images, or2182656000 under a padded128-output inventory. POT adjustment can
have a different hardware cost. Divisions/lookup, observations, retained source,
packing/decoding, scale service and ports also matter. Thus better mean error,
byte inventory and encoding visits do not alone prove lower full-device energy.
CPU runtime is not accelerator runtime; INT8/FP4 target modes remain proposed.

## Verification, evidence and interpretation

All73 affected tests pass, covering the reused integer graph, independent INT64
retirement, exact represented-source folding, midpoint ties, signed128 limits,
zeros, tails and original-source fallback. Additional tests verify nonbinary
source-scale order and equality with the old graph for binary steps.

Artifact audits independently reconstruct each campaign's28016640 prepared W8
codes and verify historical source blobs, output hashes/metrics, input matching
and static geometry/counter consistency. They do not reconstruct every hidden
activation or dynamic guard decision. Cross-campaign pilot outputs also match
their corresponding100-input subsets exactly. All raw reports, logits, logs,
parent identities and comparisons are in the
[3.84MB capsule](statistics/2026-12-06-microscale-source-controls/README.md).
No checkpoint or activation copy was added; peak model RSS stays below1.06GiB.

The application works as an integer-compatible source-format component, but
the stronger linear5 control weakens a general quality/representation claim
for this version. Any follow-up must address its actual scale/decoder/receiving
costs or improve the format, while retaining linear5 and same-codec POT5 as
controls. The present results do not select a final algorithm or establish
novelty for generic microscaling, source widening or configurable precision.
