# Range-only selection removes score work but loses to stronger quality controls

A runtime range-only rule chooses one small FP4 codebook or POT5 without
forming two candidate errors. Its source reconstruction is never worse than
POT5 on identical inputs. Complete-model and matched generative-source tests
confirm a useful implementation tradeoff, but do not establish an overall
quality, storage or energy advantage.

## Algorithm and source-local guarantee

For each current K256 source group, choose the binary base beta containing
its maximum within 120 beta. A G32 maximum at most 12 beta selects doubled
E2M1 integer levels with factor 1; a maximum at most 24 beta selects factor 2.
Otherwise, use direct POT5 with scale 8 beta. Both FP4 codebooks include the
relevant nearby POT5 points, or an endpoint closer than the next outside point.
Nearest reconstruction therefore has no larger ideal source squared error.

Containment is essential to this version: forcing factor 1 on a value of
16 beta clips it to 12 beta, while POT5 represents it exactly. The rule uses
no fitted threshold, per-network activation calibration, labels, sensitivity
metadata or receiving-product oracle. Source-error domination does not bound
weighted output error or guarantee full-network quality on altered inputs.

One bit decoder produces the bounded quarter-grid carrier. Two integer range
comparisons per G32 choose the format before value classification. Selected
FP4 values need three threshold comparisons; the other values need one integer
rounding shift. There is no fine-reference stream, squared-error score,
uncertainty margin or four-step integer-factor search. Raw range observation,
retention and decoder/quantizer service still cost resources.

Every code reconstructs on the same fine base with signed integer magnitude
at most 120. Mixed G32 choices therefore share one proposed INT8 product and one source
rescale per K256 group. This does not establish native INT8 support on a
particular accelerator.

## Complete-model result

Both MLP projections change in 36 ConvNeXtV2 layers, covering 93.40745% of
mathematical MACs. The same hundred reused exploratory inputs, checkpoint,
static W8 bank, selected operators and native output identity match all listed
controls. The ten-input pilot is a subset, not independent evaluation data.

| Case | Correct / native agreement | Logit relative L2 | Proposed source bytes |
|---|---:|---:|---:|
| uniform5 | 78 / 93 | 0.314042 | 567,806,070 |
| integer-fp4-m10 | 79 / 95 | 0.182219 | 564,274,200 |
| linear5 | 80 / 96 | 0.213081 | 594,175,666 |
| lattice-proxy | 80 / 96 | 0.175550 | 574,464,867 |
| Range-only FP4/POT5 | 81 / 93 | 0.235431 | 600,305,436 |

The new rule reduces logit error by about 25% against POT5, but remains worse
than linear5 and fixed integer FP4. Its source inventory exceeds those controls
as well. The 81 correct predictions do not establish better population accuracy;
native agreement and output-error metrics favor stronger controls.

Only 242,659,520 of 1,072,512,000 valid values choose FP4. Their 727,978,560
threshold comparisons are 77.4% fewer than fixed integer FP4, plus 829,852,480
simple POT5 rounding queries and 67,032,000 microgroup range comparisons.
Fixed FP4 instead uses 134,064,000 factor-search comparisons. These are service
inventories, not energy percentages. Both methods retain the same receiving MAC
geometry. The source-only guarantee also cannot predict later-layer inputs.

## Matched generative-source observations

The same 336 entries contain 29,687,808 values. SANA uses post-F2 coefficients
on two exploratory inputs; LTX uses four sampled native projection rows per
call at three steps of one old video trajectory. No new generator is run.

| Cohort | Range-only L2 | POT5 L2 | Linear5 L2 | Fixed integer FP4 L2 | FP4 value share |
|---|---:|---:|---:|---:|---:|
| sana-dc-ae-post-f2/input0 | 0.113696 | 0.122997 | 0.088793 | 0.104914 | 26.06% |
| sana-dc-ae-post-f2/input1 | 0.112460 | 0.122593 | 0.091095 | 0.114817 | 26.30% |
| ltx-denoiser-projection/self_attention_out | 0.097718 | 0.103994 | 0.070786 | 0.104517 | 4.56% |
| ltx-denoiser-projection/ffn_last | 0.146922 | 0.193185 | 0.131389 | 0.112925 | 37.90% |

The largest relative improvement over POT5 is in the FFN cohort. Attention
admits few FP4 values. Linear5 has smaller source error in every listed cohort.
The new source layouts are about 4.8–5.1% larger than the strong POT5 sparse-
extension layout. This rejects a universal source-quality/storage win for the
tested rule; it does not prove that cheaper range-based control is useless.

## Layout, verification and decision

Two-bit G32 tags distinguish FP4 factors 1/2, POT5 fitting signed4 and full5
POT5. Tags and a 16-bit binary base are charged. Whole-group five-bit payloads
can cost more than sparse extension indexes for isolated exceptions. No packet
codec, physical transactions or new narrow-MAC throughput are implemented.

The independent source audit uses direct binary64 normalization and all
midpoint comparisons, without the producer quarter carrier or classifier.
All codes, exponents, errors and source bounds match. It exposed 14 initial
fine_groups diagnostics that included padding; corrected replay passes. The
original numerical values were correct. All 220,000 logits in the corrected
ten/hundred-input overlap with initial runs are bit-identical, and only the
diagnostic counter changes. Artifact audits separately verify W8 and metrics.

The [3.28 MB evidence capsule](statistics/2026-12-06-range-format-selection/README.md)
preserves original and corrected runs, both failures, matching proofs and all
per-row errors. The affected suite passes 78 tests; one existing Torch JIT
deprecation warning is unrelated to numeric checks. No full hidden-activation
or physical-energy replay is claimed.

Cheap live format selection is established in
[BlockDialect](https://arxiv.org/html/2501.01144v5), and mixed codebooks with a
common compute representation also appear in
[MixFP4](https://arxiv.org/html/2605.31035v1). This experiment is a constrained
algorithm variant and useful baseline, not a claimed new format family or
complete PhD contribution. Further work should target a charged representation,
scheduling or source-lifetime advantage with complete task-quality checks,
rather than infer an energy win from fewer controller operations alone.
