# Whole-model low-bit extension: useful component, small adaptive byte gain

Both MLP projections of cached ConvNeXtV2 Tiny were changed in actual forward
execution, covering 93.40745% of mathematical matrix/convolution MACs. On two
disjoint existing 100-image sets, a fixed overflow budget gives 80/82 correct
answers versus 78/80 for uniform5. It gains two and loses no correct answers
against uniform5 in each set, while increasing average logit error. The sample
does not establish an accuracy improvement or population equivalence.

Most apparent compression comes from giving the uniform5 baseline the same
LOW4/extension representation: about 16.64% fewer logical source bytes than a
dense5 layout. Adaptivity adds only 0.47–0.48% byte reduction, decreases the
diagnostic nonzero-weight repair count by 36.5–37.1%, and increases encoding
visits by 3.80–3.83%. These are representation/work inventories, not energy.

## Algorithm and actual execution

For each current source row and logical K group of at most256 values, observe
the maximum and obtain the smallest containing binary step for symmetric
4/5/6/8-bit RNE quantization. No activation calibration or per-layer precision
map is used. Prepared W8 weights are identical across activation cases.

The adaptive reference tries fine5 in128-value chunks. Count codes outside
signed LOW4 range [−8,7]. If the count exceeds the budget, stop and re-encode
the retained original row on its direct coarse4 grid. Otherwise retain fine5,
including fine rows needing zero extensions. A zero width budget bypasses the
trial; zero source rows skip encoding. The two unchanged global policies are
budget8 and `min(K, floor(16*K/fullN))`. All eight cases were retained, without
tuning parameters between pilot, first100 and follow-up100.

For a fine5 code q, h = floor((q+8)/16) and LOW = q−16h. The nonzero h is ±1
and recoverable from LOW's sign plus a position flag. This is established
signed-digit arithmetic. It is not a new multiplier, and uniform5 must receive
the same codec/gating opportunity as an adaptive case.

Actual products use expanded signed8 codes, CPU INT8/INT32 K256 products, FP32
W-step multiplication, binary activation rescaling, ordered K-group FP32 sums
and bias. They feed subsequent layers. No additional product chooses a mode.
Convolutions, classifier and remaining operations retain native FP32 behavior.
The weights-only control instead uses reconstructed W8 and ordinary FP32
Linear; this distinct arithmetic is explicit. Old eighteen-output-projection
controls have different scope and are not substituted for these36 projections.

## Two complete 100-input campaigns

Both use native224px preprocessing, the original1000-class head and ten images
per Imagenette class. Offsets30 and50 have zero processed-input overlap. Images
were used in older research; these are separate exploratory sets, not globally
untouched holdouts. The ten-input pilot is contained in the first100.

| Case | Correct, first / follow-up | Native prediction agreement | Logit relative L2 |
|---|---:|---:|---:|
| Native | 79 / 83 | 100 / 100 | 0 / 0 |
| W8-only, native FP32 Linear | 80 / 82 | 99 / 97 | 0.017253 / 0.016798 |
| Uniform8 | 81 / 84 | 98 / 96 | 0.033458 / 0.032745 |
| Uniform6 | 80 / 82 | 94 / 96 | 0.145395 / 0.137633 |
| Uniform5 | 78 / 80 | 93 / 92 | 0.314042 / 0.321038 |
| Uniform4 | 66 / 70 | 78 / 77 | 0.903070 / 0.911005 |
| Fine5, budget8 | 80 / 82 | 93 / 93 | 0.323622 / 0.335943 |
| Fine5, width16 | 78 / 82 | 91 / 93 | 0.338874 / 0.340455 |

Equal correctness counts are not equal predictions. Width16 gains/loses1/1
relative to uniform5 on the first set and3/1 on the follow-up. Budget8 gains/
loses2/0 on both. Its average logit error nevertheless exceeds uniform5. These
observations do not identify a causal error-compensation mechanism; the
separate [finite-component diagnostic](2026-12-06-refinement-error-components.md)
illustrates why such explanations require direct checks.

## Strong representation baseline and obligations

All sizes below sum source representations over100 images and36 calls/image,
before N-panel replay or physical alignment. They are not resident capacity or
measured memory traffic. A hypothetical adaptive packet has two exponent bytes,
one descriptor byte, packed LOW4, and the shorter of a position list or bitmap.
Uniform5 uses that same packet; its dense5 alternative needs681109800 bytes.
Uniform4/6/8 instead use dense fixed-width payload and two exponent bytes/group.
Packets are not actually emitted by this whole-model reference.

| Case | Proposed source layout bytes, first / follow-up | Encoding visits | Diagnostic nonzero-weight repair products |
|---|---:|---:|---:|
| Uniform8 | 1083301800 / 1083301800 | 1072512000 / 1072512000 | — |
| Uniform6 | 815173800 / 815173800 | 1072512000 / 1072512000 | — |
| Uniform5, same packet | 567806070 / 567767998 | 1072512000 / 1072512000 | 7282853191 / 7244530121 |
| Uniform4 | 547045800 / 547045800 | 1072512000 / 1072512000 | — |
| Budget8 | 565099311 / 565111596 | 1113629440 / 1113237664 | 4580137491 / 4599503147 |
| Width16 | 563423337 / 563428020 | 1146483872 / 1146490208 | 2771163297 / 2777263255 |

Width16 saves0.76–0.77% of source layout bytes and61.7–61.9% of diagnostic
repair products relative to uniform5, but adds6.90% encoding visits. All cases
retain416179814400 mathematical MACs in selected layers per100 images. The
budget8 reduction in repair count is only0.64–0.65% of that dense count; this
ratio mixes different arithmetic primitives and is not their energy ratio.
A fused native5 multiplier with equivalent operand gating is a strong control.

Range acquisition, two possible encodings, retained source, packing/decoding,
metadata, banking and partial sums remain costs. Layout reduction need not
remove a256-byte transaction: LOW4 and dense5 can both fit one frame before
interface-specific headers/alignment. Native INT4/INT5 and doubled throughput
are not assumed target capabilities. The original FP32 inputs in this CPU
study are not a matched BF16 producer-traffic measurement.

## Model observations and next gate

In the first100 uniform5 trace, expansion inputs (`fc1`) contain20% of source
values but approximately74% of repair opportunities because of output fanout.
Contraction inputs (`fc2`) contain the other80%. Budget8 keeps89.0%/98.6% of
their groups fine; width16 keeps63.5%/99.85%. These are specific model/capture
characteristics, not universal MLP behavior or offline policy requirements.

The component preserves useful low-bit quality in actual network computation,
but its incremental byte saving is small against the stronger uniform5 codec.
Do not promote it to a thesis-level energy result or expand a threshold sweep
on these same inputs. A next comparison should test a genuinely stronger
format/dataflow alternative, with physical service costs and unchanged quality
controls, before adding controller complexity.

## Verification and preserved evidence

All61 affected quantizer, wrapper, integer, artifact-audit and previous
prefix/component tests pass. Small oracles cover direct historical POT grids,
tails, all signed5 values, lane stopping, zero-overflow refinement, independent
INT64 products and wrapper restoration. Original weights and native outputs
are unchanged after all wrappers in every complete campaign.

Independent artifact audits reconstruct28016640 prepared weight codes per
campaign, verify all logit metrics and static source/product/padding inventory,
and preserve43200 selected calls across the two100 sets. Initial audit covers
another2160 pilot calls and80000 identical pilot/main logit values. They do
not independently rerun hidden activations or all dynamic masks. All producer
source hashes match across campaigns; the later source revision adds only the
auditor. Peak model RSS remains below1.04GiB under a1800M/zero-swap cap. CPU
runtime is not interpreted as accelerator runtime.

The [6.4MB evidence capsule](statistics/2026-12-06-lowbit-extension-vision/README.md)
preserves all three model reports/logits, both audits, logs, the follow-up
prespecification and derived comparison. No source tensors or duplicate
weight checkpoint are retained. The next experiment can therefore build on
both the positive component and its unfavorable cost/quality boundaries.
