# Code-only budgets in complete ConvNeXtV2 inference — 4 December 2026

The pinned ConvNeXtV2-Tiny checkpoint runs on a fixed Imagenette validation
subset: 100 images, ten per class, with the original 1,000-class head. Input
images, preprocessing, checkpoint hashes and complete logits are recorded.
Only the 36 MLP Linear activation operands change; weights remain FP32.
Those layers cover 93.407% of the model's 4,455,531,264 matrix/convolution MACs
per image. This is a logical denominator, not an energy breakdown.

The [integer budget](../../../docs/integer-precision-budget.md) chooses a lower
source precision or small-code zeroing relative to a fine INT8 query on each
current input. This is neither training nor per-network activation calibration.
It is a reconstructed-operand CPU oracle, not packed low-bit execution or an
implementation in the custom engine. Original tensors remain available.

## Guarded 100-image results

“Agreement” counts predictions identical to the native model; it differs from
accuracy. “Coarse MAC share” counts products receiving coarse activation codes
as a fraction of all model matrix/convolution products. It is not speedup.

| Activation policy | Correct / 100 | Native agreement / 100 | Coarse MAC share | Relative logit L2 vs native |
|---|---:|---:|---:|---:|
| Native FP32 | 81 | 100 | — | 0 |
| Fine INT8 | 81 | 100 | 0% | 0.01796 |
| Uniform INT4 | 78 | 89 | 93.407% | 0.53648 |
| Adaptive INT4, tolerance 1/4 | 78 | 94 | 58.447% | 0.27876 |
| Adaptive INT4, tolerance 1/8 | 81 | 100 | 7.663% | 0.04274 |
| Adaptive INT6, tolerance 1/16 | 81 | 100 | 60.562% | 0.04157 |
| Zero codes of magnitude ≤1, tolerance 1/64 | 81 | 100 | 0% | 0.01947 |
| Zero codes of magnitude ≤2, tolerance 1/32 | 81 | 100 | 0% | 0.02293 |
| Zero codes of magnitude ≤2, tolerance 1/8 | 81 | 99 | 0% | 0.09903 |
| INT4-or-zeroing combination, tolerance 1/8 | 81 | 99 | 7.724% | 0.10585 |

Each group takes at most one action. Combining actions does not establish a
global budget. The looser INT4 policy loses accuracy; strict INT4 is numerically
conservative but covers only a small fraction of products. INT6 covers more,
but its usefulness depends on actual supported arithmetic and transport.

## Cheaper controls

These content-independent policies allocate no observer summaries. Uniform
controls lower all eligible operands. Flat-period controls select by flattened
group index; phase controls rotate the pattern across rows and channel groups
to avoid permanently favoring one group. Actual MAC rates are measured and
are close to, rather than exactly matched to, the adaptive rates.

| Control | Correct / 100 | Native agreement / 100 | Coarse MAC share | Relative logit L2 |
|---|---:|---:|---:|---:|
| Uniform INT6 | 81 | 99 | 93.407% | 0.11563 |
| Uniform INT7 | 81 | 99 | 93.407% | 0.09155 |
| Flat INT4, one of twelve | 80 | 99 | 8.724% | 0.10434 |
| Rotated INT4, one of twelve | 80 | 99 | 7.853% | 0.08362 |
| Flat INT6, two of three | 81 | 99 | 62.316% | 0.09236 |
| Rotated INT6, two of three | 80 | 97 | 62.316% | 0.08453 |

Repeated native and fine-INT8 logits are byte-identical across the three
100-image campaigns. Uniform INT6 is a strong accuracy baseline. The adaptive
policy improves prediction agreement and logit fidelity in this sample, but
does not establish statistical superiority, a universal tolerance or a physical
energy advantage. This is not full ImageNet evaluation.

## Arithmetic discovery and limits

The original 20-image discovery is preserved separately. Some unguarded
pruning/hybrid groups exceeded the local budget after FP32 operand storage,
although the real-source criterion passed. The general integer reserve fixes
that boundary; all guarded 100-image adaptive cases report zero post-store
diagnostic violations. An exact-rational boundary witness and guard proof are
included in the source tests. Logits and masks alone do not independently
verify intermediate operands: the metric auditor explicitly records that limit.

Legacy reports used an FP32 reference norm in one logit-relative metric.
Their raw reports are retained unchanged; audits verify that arithmetic and
emit corrected FP64 metrics used in the tables above. Future runs explicitly
declare FP64 logit norms. Predictions, accuracy and stored logits are unaffected.

Zeroing raises the selected MLP source-value zero fraction from the fine
baseline's 4.729% to about 20.718% at tolerance 1/8. These are trajectory-specific
source counts, not a zero-MAC or energy fraction. In any nonzero normalized
group, a maximum code ±127 survives both mappings, so these policies create
no additional entirely zero K256 vectors. Additional zeros offer operand-gating
opportunities, not automatic vector skipping or shorter execution.

Current matrix modes, weight width, RHS/result traffic, lookup ports, buffering,
mode/cohort scheduling and metadata remain unpriced. FP32 weights in this oracle
must not be interpreted as a complete INT4/INT6/INT8 multiplier datapath.
The three guarded campaigns peaked near 1 GiB RSS with zero swap under an
1,800-MiB memory cap and two CPU threads. CPU times are not target timings.

## Reproduce and inspect

The capsule contains four model campaigns, their four independent audits,
the repeated-control comparison and full shape inventory. All logits and
packed selection masks are retained. Images and checkpoint weights are not
duplicated; their pinned sources and individual hashes are supplied.

Install the existing pinned requirements. Place the pinned checkpoint and
Imagenette2-160 validation data in their normal local caches; scripts refuse
to download them. For the main guarded experiment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
python scripts/probe_cpu_code_budget_vision.py --per-class 10 \
    --output results/code-budget-vision-replayed
```

Use the preserved case lists for the separate control campaigns. The original
20-image arithmetic discovery requires its recorded historical source revision;
current sources enable the guard. `audit_cpu_code_budget_vision.py` checks hashes,
WNID labels, logits, mask inventories and logical MAC totals without importing
Torch or timm. `compare_code_budget_campaigns.py` binds repeated controls and
collects the corrected metrics. Audit scope and inherited assumptions are explicit.
