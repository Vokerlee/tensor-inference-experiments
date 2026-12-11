# ConvNeXt-V2 Tiny

2023 architectural control: depthwise spatial filtering, dense channel mixing and global response normalization. The pinned checkpoint has a1000-class ImageNet head.

[Complete-row common-mask controls](../../reports/2026-12-04-shared-zero-cohorts.md)
reuse one K768/N128 receiver panel at configured 768px. Grouped INT4 has 78.952%
scalar zeros but no K256 block reduction across 128-row cohorts. A unified
whole-vector/weight-panel range gives 11.111% fewer row-block invocations at
that size, with higher local error. Smaller cohorts trade more compaction for
more weight configurations; no whole-network quality or hardware energy gain
is established. All codes, masks and independent replay evidence are retained.

- Source: [paper](https://arxiv.org/abs/2301.00808v1).
- Checkpoint/configuration: `timm/convnextv2_tiny.fcmae_ft_in22k_in1k` at `b1dd46230e80bf4cc3fa0c3c905db2c3ec53a817`.
- Profile input: 224×224 image, batch1.
- Parameters in this scope: 28,635,496; hypothetical BF16 parameter storage: 57,270,992 bytes. This excludes buffers, activations, workspace and additional encoded copies.
- Evidence: meta-device shape execution, without numerical pretrained weights.

| Measured shape statistic | Value |
|---|---:|
| Matrix and convolution MACs | 4,455,531,264 |
| Dense linear +1×1-convolution MAC share | 93.4247% |
| Spatial-convolution MAC share | 6.5753% |
| Depthwise MAC share | 2.3590% |

The denominator includes matrix and convolution products, not all operations.
These are neither energy shares nor a compute-bound classification. Operator
normalization, activation, memory and control costs need separate evidence.

[Complete immutable profile](geometry-2026-11-23.json) retains every recorded convolution, dense
matrix shape, interface-capacity comparison, source revision/hash and scope
limitation. FP8 K256 capacity is hypothetical: its numerical suitability is
not established by this shape profile. Output-vector capacity is not SRAM
traffic or output cadence.

[Paired precision numerical report](../../reports/2026-11-23-paired-precision.md)
records the fixed-K128 baseline, uniform FP8 and live-bound policies. Complete
statistics, exact input/checkpoint conditions and limitations accompany the report.

[Preserved scientific statistics](../../reports/statistics/2026-11-23/models.md#convnextv2-tiny)
include the complete dated records available at this snapshot, including earlier
exploratory runs. Consult their original conditions and source status.

[Extended moment/cohort/phase statistics](../../reports/statistics/2026-11-23-adaptive/README.md)
preserve all subsequent comparisons. ConvNeXt-V2 includes a separate1000-image
Imagenette holdout at allocation offset100; DINO records descriptor diagnostics.
Preliminary and unfavorable results remain distinguishable from clean evidence.

[Selective finite-reference observations](../../reports/2026-11-24-selective-reference.md)
validate intermediate/final BF16 fidelity and dynamic-controller arrays on the
same three declared Imagenette inputs. Both selective implementations are slower
than the complete native reference. All per-case timings and full controller
arrays are preserved; this is software-emulation evidence, not device energy
or population task accuracy. Early CNN layers contain successive32-row control blocks.

## Whole-model code-budget controls — 4 December 2026

The [CPU activation-budget capsule](../../reports/statistics/2026-12-04-code-budget-vision)
covers 100 fixed validation images with original FP32 weights. MLP operands
represent 93.407% of matrix/convolution MACs. Fine INT8 preserves all native
predictions in this sample. Uniform INT4 changes eleven; strict adaptive INT4
preserves all while selecting coarse operands for 7.663% of whole-model MACs.
Adaptive INT6 covers 60.562% and preserves all predictions; uniform and periodic
controls remain strong comparators and are retained.

Small-code zeroing increases source zeros but cannot remove a complete nonzero
K256 group, because its normalized maximum survives. The combined policy can
change predictions even when separate policies preserve them. A real-source
error budget also needs an explicit reserve for FP32 operand storage. These
observations and unfavorable controls are preserved; they do not establish
packed execution, supported INT6 hardware, global quality or energy gains.

The [fixed-INT8-weight follow-up](../../reports/statistics/2026-12-04-code-budget-fixed-weights)
checks the same100 inputs with per-output-channel K256 weight vectors. Fine
INT8 and strict adaptive INT4 still preserve all native predictions. The
combined INT4/pruning policy changes three predictions and loses two correct
answers, despite unchanged accuracy for either constituent separately.
The corrected complete replay passes independent weight/logit/mask audits;
the initial artifact-name collision and rejected audit remain preserved.

Conditional compact-tail byte accounting gives only1.200% source savings for
strict INT4, or0.244% when adding one unchanged final FP32 Linear write. Actual
buffer residency, normalization passes, RHS transfers and hardware energy are
separate. In particular, global response normalization requires spatial
statistics before its output can be produced; a Linear-input encoding does not
by itself remove the expanded intermediate's earlier FP32 lifetime.

The [GRN source-retention study](../../reports/statistics/2026-12-04-grn-retention)
adds six100-image controls before global normalization. BF16 and INT8 source
queries, with original or recomputed spatial statistics, preserve all native
predictions in this subset. G128 storage is declared separately from K256
receiving quantization. It gives relative logit L2 of0.02631 versus0.02752 for
G256 recomputed-stat storage, at slightly greater scale metadata cost.

Lossless exponent32 coding is an important BF16 baseline: the first source
needs2.044–2.086MB, compared with1.242MB for INT8 G128 and2.408MB for raw BF16.
Workspace changes the capacity result; encoded size alone does not establish a
legal bank schedule. INT8 zeros are only about5.6–6.1% here, so a plain zero-mask
storage scheme expands the data before extra metadata. Complete state/output
records and unfavorable comparisons remain available in the capsule.


## Pre-GRN precision families and matched controls — 4 December 2026

The [full precision-family study](../../reports/2026-12-04-grn-precision-families.md)
retains eleven100-image runs plus the earlier fine8 control. Remapped uniform6
preserves100 original predictions with6.7032MB counted GRN source bytes/image
versus8.848224MB for fine8. Adaptive families alter1–9 original predictions;
local source budgets do not certify final quality. Direct6 has smaller logit L2
than remapped uniform6 but changes two predictions, showing that logit norm
alone does not order task outcomes. These are small fixed-subset observations.

A stronger sequential lossless BF16 baseline already fits the illustrative2MiB
budget with96KiB reserved on all100 first-layer observations; do not claim an
exclusive capacity transition from INT8. A separate828-packet shared-scale
four-cell pilot saves about7–8% more payload at moderate local tolerances,
with all81 allocations independently enumerated. It has no full-network or
hardware validation yet. All states, masks, controls and unfavorable outcomes
are retained in the linked capsule; no new model download was required.


## Shared-scale cells and disjoint holdout — 4 December 2026

The [packet validation](../../reports/2026-12-04-shared-scale-packet-validation.md)
retains five100-image policies and three additional200-image holdout policies.
At a1/16 local budget, four pooled32-value cells sharing one128-value range
scale preserve100 development predictions at6.9780MB/image, versus7.3953MB
for whole-packet selection. Independent cells cost7.6250MB and change one.
This does not establish a general quality or energy advantage.

The disjoint200-image holdout has161 correct answers for fine8, uniform6 and
pooled1/16. Uniform6 changes seven predictions relative to fine8; pooled changes
six. Their sole mutual difference is an example both classify incorrectly.
Pooled storage is about4.1% larger but has smaller logit L2. Do not call this
an accuracy win. With two unchanged FP32 edges, conditional source-path byte
savings become4.33% pooled and4.97% uniform6 before weights/other work.

All recorded statistics and states remain in verified bounded NPZ shards;
all source/model audits pass, along with79 affected tests. The largest new
container is23.15MiB, and bounded CPU runs needed at most1231MiB RSS. Chunking
preserves evidence and limits host memory; it is not target hardware tiling.

[Complete receiver-row state comparison](../../reports/2026-12-04-full-row-accumulator.md)
captures all 9,216 rows of stage1/block0 FC2 at configured 768px input, using
128 valid output columns. All 4,608 nonterminal cohorts fit the tested exact
INT24 representation. Ordinary FP16 halves logical feedback with very small
additional local error, making it a necessary stronger baseline. This one-image
native CPU capture is separate from the task evaluations above; no storage
policy is installed in its network trajectory. Raw data and independent audit
are preserved with exact scope and source hashes.

## Local spatial precision and row elision — 4 December 2026

The [spatial-basis study](../../reports/2026-12-04-spatial-precision.md) changes
all18 MLP output projections, covering46.7037% of matrix/convolution mathematical
MACs at224px. Complete4x4 spatial blocks use Haar coefficients, a current-input
integer error budget and whole-row0/4/6/8 modes; real incomplete boundaries use
direct8. Channel weights remain unchanged across basis selection, and bias is
applied after inverse transformation. No calibration or extra selector GEMM.

On100 inputs disjoint from the20 mechanism pilots, Haar energy-t4 removes8.48%
of whole-model mathematical MACs, with80 correct answers and94 native prediction
agreements. Uniform POT6 has81 correct/96 agreements and no row elision. The
adaptive format counts601.525MB source codes/scales/modes across100 inputs,
versus651.151MB POT6. Fixed LL8/detail4 is smaller still, at519.058MB, with80
correct/97 agreements and no row removal. These are quality/work/storage
tradeoffs, not a population accuracy or energy win.

The same-budget identity control has78 correct and removes3.70% whole MACs,
but avoids forward/inverse transforms. A previous max-residual controller was
weak at matched prediction agreement and is retained in the complete capsule.
Inverse placement can reverse a conditional result-traffic benefit: fused
inverse gives-15.31%, materialized inverse+9.25%, relative to SRAM-mediated K
partials; PE-local K retention removes that saving. Packed layout, source
placement, weight reuse and inverse bandwidth remain implementation gates.

All logits, modes and source-certificate traces are preserved and29,520 calls
are independently artifact-audited. Torch computes reconstructed FP32 operands
with prepared W8 weights; grouped integer hardware arithmetic and physical
energy are not measured. WCC, STaMP and ASC already establish related transform,
mixed-precision and live compression mechanisms; generality or novelty does not
follow from this one-model experiment.

The [concrete packet follow-up](../../reports/2026-12-04-spatial-source-packets.md)
charges K-major strip alignment, mode headers, directory, scales and real edges.
Haar t4 uses614.807MB across the same100 saved mode traces versus651.590MB
continuous POT6 (-5.645%); uncached header walks leave4.210%. An actual one-source
wire roundtrip preserves602,112 coefficient values numerically, with37,940 zero
sign changes. An independent auditor checks wire codes and all9000 mode/geometry
ledgers. Full-model packed execution and physical pipeline costs remain untested.


## Grouped integer arithmetic and inverse resources — 4 December 2026

The [matched integer follow-up](../../reports/2026-12-04-spatial-integer-resources.md)
uses actual CPU INT8/INT32 K256 products, W8 scale multiplication, current POT
rescaling and ordered FP32 partial addition. Explicit and scale-folded inverse
variants have byte-identical full100 logits, source modes and certificate
arrays (7204 arrays checked). Folding removes207,335,712 valid-channel scalar
half operations; forward source normalization remains explicit.

Integer Haar t4 has80 correct/94 native agreements and removes8.489% whole-model
mathematical MACs. Matched direct POT6 has80/97. This is the same100 inputs used
before, not a new held-out selection. Do not mix the older FP32-QDQ quality
oracle with this arithmetic: their later mode decisions differ on2.393% of rows,
although first-receiver modes are identical and fixed-input local arithmetic
is close. This does not isolate a universal propagation law.

Constructive input0 receiver service improves by1.925% with two inverse vector
lanes/two buffers and3.644% with four lanes/two buffers under the declared
latencies. One buffer or one lane loses. Ticks are not target cycles; source,
decode, ports, routing, bank effects and PPA remain unpriced. Safe dense-index
partial state prevents a false capacity saving from in-place sparse expansion.
Neither accuracy dominance nor end-to-end hardware speed/energy is established.
The complete capsule preserves all explicit/folded controls, model data and
independent metric, budget, weight, operation and reservation audits.


A [native mask ceiling](../../reports/2026-12-04-spatial-integer-resources.md#native-mask-ceiling-follow-up)
on49 existing B4 blocks finds638 retained rows possible versus695 with fixed
admission. Ascending omission-error cost reaches the same row count; an
exhaustive inverse-cost choice saves only28 further vector adds. Retained rows
are fine8 in this diagnostic, so neither source-byte improvement nor full-model
quality follows. All masks/frontiers/statistics are preserved. This favors a
simple-order control before a more complex hardware mask solver on this source.


## Bounded omission ordering and disjoint check — 4 December 2026

The [ordering follow-up](../../reports/2026-12-04-spatial-ordering.md) keeps the
same source-only fine8 error budget and narrowing priority, but orders whole-row
admissions by exact current cost or integer leading-bit rank. Known odd-even16
sorting uses63 comparators/depth10 and stable4-bit tags, with64-bit versus7-bit
keys. Counts are not target cycles, circuit area or energy.

On the same100 development images, exact/coarse orders keep80 correct answers,
with97/96 native agreements versus94 fixed. Whole-model mathematical MAC removal
is10.57%/10.50%; concrete source bytes543.237/557.721MB versus651.590MB direct
POT6. Source observation, transform and inverse/dataflow overhead remain costs.
The conditional input0 four-lane inverse schedule improves by about4.9%, with
one-lane variants still slower. No whole-device performance/energy claim.

The next200 images (20/class, offset50; zero overlap with this development set)
have173 native correct,174 direct POT6,168 fixed,168 exact and169 coarse. The
quality/cost tradeoff therefore does not establish accuracy dominance. All
outputs, per-row costs, routing, source certificates and unfavorable cases are
preserved. Independent audits cover19800 calls and737100 admission/budget tiles;
all57 relevant tests pass. No new model/data download, training or calibration.

## Native operand capacity and stronger direct controls — 4 December 2026

The [capacity follow-up](../../reports/2026-12-04-spatial-cohort-capacity.md)
uses fixed 64/72/80/88/96 crops of one retained 96×96×768 MLP-output operand.
These are overlapping operand studies, not new full-model accuracy samples.
Direct 4/5/6/7/8-bit payloads and adaptive modes share explicit argument/result
budgets, charged source/inverse workspace and dense M-indexed partial state.
Final FP32 output must stream out; FP16 feedback is a storage control only.

At illustrative 2 MiB budgets and crop 88, exact t4 changes three source cohorts
to two relative to direct 6-bit, reducing weight programs from nine to six.
Direct 5-bit achieves the same crossing with lower source reconstruction MSE.
It requires no special multiplier: payloads decode into the same INT8 products.
At crop 96, all three cases need three cohorts because result capacity matters.

Exact t4 beats direct 5-bit cohort counts in only 28 of 500 chosen contracts,
ties in 431 and loses in 41. It still removes receiving matrix rows, so this
does not rank full-device energy. Stricter t6 never improves cohort counts
against direct 6-bit here. Source quality is not receiving/task quality; direct
5-bit whole-model quality remains unmeasured. Both raw profiles and independent
audits preserve 10000 plans and 48869 cohorts. No target cycles/energy claim.

## Whole-model odd-bit controls — 4 December 2026

The [direct-precision follow-up](../../reports/2026-12-04-spatial-odd-model-controls.md)
runs actual grouped INT8/INT32 products with fixed 4/5/7-bit activation codes
on the same already-used 100/200 inputs. Checkpoint, processed inputs, geometry,
prepared weights and native output arrays match the earlier reports exactly.
No new dataset/model download, training or calibration was used.

At 100 inputs, direct5 gives 81 correct/95 native agreements, versus ordered
Haar t4 at 80/97. At 200, direct5 gives 173/191, versus exact/coarse Haar at
168/186 and 169/186. Native also has 173 correct, but direct5 gains four and
loses four correct answers relative to it: equal counts are not output identity.
The 200 inputs are not a new untouched holdout for these measurements.

Exact Haar source size is only 0.22%/0.07% below direct5, with coarse ordering
larger than direct5. Haar still removes about 10.5% of whole mathematical MACs;
its source observation, transform, ordering and inverse costs remain additional.
On 200 inputs its average logit error is smaller than direct5 despite fewer
correct answers. Neither that error metric nor source size establishes task
quality or total hardware energy. All outputs and modes are retained; independent
artifact checks cover 16200 calls. Direct odd-bit payloads unpack into INT8 and
do not imply special multiplier throughput or packed whole-model execution.

## Joint row/precision decisions — 4 December 2026

The [joint-mode follow-up](../../reports/2026-12-04-spatial-joint-modes.md)
preserves four clean-source100/200-input runs, including transform-free controls.
At200 inputs, Haar t6 with zero retained-row price gives173 correct/197 native
agreements at6.53% fewer source bytes than direct6(174/193), removing1.59% of
whole mathematical MACs. A fixed1536 byte-equivalent row price gives175/197,
2.38% fewer bytes and2.47% mathematical-MAC skipping. Neither task-count change
is population accuracy evidence, and source B is not physical traffic.

A looser t4 budget with zero row price reduces source bytes13.06% versus direct5
and removes6.07% of mathematical MACs, but gives170 correct versus173. Identity
controls can reach177 correct while requiring more source B than direct6.
Mean logit error, individual predictions and aggregate correctness remain
different measurements. These are existing exploratory inputs, not new holdouts.

Joint policies need roughly59–61million nominal64-bit score comparisons on200
inputs; Haar also needs transform/inverse work. Independent audits preserve
43200 calls and1965600 packets across all runs. The next gate is a charged
source/controller/inverse schedule, not an asserted hardware-energy win.

## Decision-preserving controller work — 4 December 2026

The [threshold/hint replay](../../reports/2026-12-04-spatial-joint-thresholds.md)
checks62899200 actual bracket row choices on1965600 packets. Shared thresholds
preserve all modes. Causal previous-price search reduces total checks48.64%,
median3 reduces48.93% and Q4 EMAhalf reduces47.98%, while some packets worsen
and the worst case becomes9 checks. Predictors reset per input/layer call and
never use the current threshold to predict its seed.

These are exact bracket checks and monotone-predicate work replay, not another
network inference or physical controller measurement. The previously observed
network outputs stay applicable only because modes are unchanged. Source
observation, transform/inverse, buffer and port costs remain unchanged. This
grouped result supports a future source-service gate without claiming energy.

## Matched source/receiver cost gate — 4 December 2026

The [new source-cost follow-up](../../reports/2026-12-04-spatial-joint-source-costs.md)
uses matching joint wire policies and independently checks14400 call ledgers.
On input0 with four inverse lanes/two buffers, Haar t6 loses0.95–1.18% abstract
receiver service despite assuming prepared sources. Haar t4 gains0.56–3.26%;
fewer lanes can lose. These are conditional service units, not target cycles.

Materialized fine8 staging adds1.31–1.51GB local traffic per100 inputs across
these policies. Source staging occurs once, while encoded payload reads repeat
per N128 panel. Price1536 t6 has smaller one-copy storage than direct6 but
83072B more encoded execution traffic under the cache contract. Different
layers' reuse factors matter; storage savings cannot substitute for a ledger.

Known source transforms and observers remain large operation inventories, with
separate bank/port and global-statistic readiness obligations. The results
motivate a change in source dataflow or a broader convolution path, not an
asserted total-energy impossibility or a claim that cheap comparison suffices.
All packets, modes, inverse values, unfavorable schedules and logs are retained.

## Early spatial retention across GRN — 4 December 2026

The [new local transport study](../../reports/2026-12-04-spatial-grn-transport.md)
checks eighteen native pre-GRN operands from one reused224px image. Hooked/
unhooked/native-parent logits are byte-identical. Original current-input norms
are preserved; transported bias is LL-only inside each complete Haar block.
All1809 t4 and79 t6 omitted detail rows remain zero after GRN.

Early t4 uses4.714MB summed storage versus raw5 at5.445MB, with larger pooled
local output error0.27537 versus0.24485; potential receiving MAC removal is12.654%.
T6 uses5.861MB versus raw6 at6.516MB, error0.14602 versus0.12311 and only0.756%
potential MAC removal. Summed storage is not peak memory and these local cases
do not compose into a changed network. No receiving products or task result
were measured. Independent replay checks144 outputs and1638 fresh-source budgets.

The result motivates a paired normalization/receiver integration with explicit
post-gain requantization and matrix bias after inverse. It applies to the GRN->
linear adjacency, not arbitrary normalization/nonlinearity graphs. Known basis
invariance is not novelty and all source/buffer/inverse/physical costs remain.


## Current normalization gains and pre-barrier storage —2026-12-04

One existing native224 input supplies eighteen local GRN->fc2 comparisons.
216 early-source and54 BF16-retained post-GRN integer outputs pass independent
bytewise arithmetic replay. Original current norms are preserved; these local
cases do not form a modified classifier trajectory or task-quality result.

- Current gain placement has opposite shape costs: M/N32.67 at stage0,
  4.08 at stage1,0.510 at stage2 and0.0638 at stage3. Moving all gains to
  weights increases total gain/recode values despite early-stage savings.
- Direct early8 weight-side retains8660928B summed versus17160192B BF16,
  with pooled local receiver error0.00921 versus post8 0.01010. Largest retained
  sources1216768/2408448B exclude scratch/current norms. Layer rankings differ;
  dynamic weight programming/reuse is unpriced, and basis8 adds transforms.
- Strong post5/6 controls weaken early jointt4/t6 claims. Norm-weighted constant
  K256 gains have large source residuals0.346–0.857, a weak shortcut rather
  than an exact replacement for channel-dependent gain.

[Arithmetic, stage costs and scope](../../reports/2026-12-04-grn-gain-placement.md)
and [all statistics](../../reports/statistics/2026-12-04-grn-gain-placement/README.md)
retain the observations. No target energy or full-network improvement follows.


## Whole-network current-statistic placement — 5 December 2026

The [paired study](../../reports/2026-12-05-grn-paired-inference.md) changes all 18
GRN/fc2 pairs and independently replays12600 receiver invocations on 100 reused
images. Surrounding operators remain FP32; current statistics use each actual
modified input. Native/post8 have 80 correct, early8-a/w and shape hybrid 82. Four
predictions change for each early path: two corrected, two changed while wrong,
zero correct lost. Small reused counts do not establish population gains.

- Post8 whole-logit relative L2 0.028408 is smaller than early8-w 0.041536,
  reversing the earlier isolated native-receiver ranking. Different references
  and trajectories preclude treating this as a formal theorem/counterexample.
- Strong lossless BF16 counts average 13.459MB versus early8 8.661MB summed
  retained representations; largest1.931/1.217MB. These exclude producer queues,
  concurrent buffers/ports and physical transfers, not whole-network RAM.
- Shape-only M>=4*N hybrid keeps the early maximum and reduces current weight
  preparation 95.73% to 552,960 values/image; no target energy/speed claim.
- The 20-image pilot is included within 100, not an independent holdout. Shared
  logits and 2,160 receiver records are byte-identical. All traces/logs are saved.


## Causal producer-panel source contract — 5 December 2026

The [source and lifetime gate](../../reports/2026-12-05-producer-range-join.md)
splits eighteen native operands into producer128 panels and joins receiver256
POT-scale groups. For each of 2/4/6/8 bits, all codes/exponents match independent
direct FP64 quantization of original FP32 values. BF16 casting and discarding
the continuation bit lose that exactness. This reuses known rounding information;
the explicit FP32 format is a reference implementation change, not new arithmetic.

Substitution along three complete modified trajectories on the same 100 inputs
preserves 5,400 receiving records and all logits; 4,200 calls actually use early
coding. All current source codes/scales/widths match. This is equivalence to the
audited parent, not a new independent quality cohort. Parent quality limitations
remain. Native outputs before substitution and after restoration are checked.

Producer order changes the footprint conclusion: on M3136/C384, source-only
peak under panel-major single-service is 2,415,104B raw versus 1,273,236B carrier;
32-row raw ordering lowers its peak to 1,229,376B. Repeated panel visits need
not be actual weight reloads if resident. Concurrent operands, bank/port service,
additional fine encoder/recoder and actual physical traffic are unpriced.
No target energy, cycle or complete local-memory-fit claim follows.


## Current affine source controls — 5 December 2026

The [matched source gate](../../reports/2026-12-05-affine-source-controls.md)
compares ten real packed formats on eighteen native pre-GRN tensors. POT
affine4/c128 has source/gained relative error0.17013/0.20993 versus symmetric5
0.17931/0.21591, with14.79% fewer packed bytes. Ordinary FP32-scale affine4 has
smaller source error but larger gained error than corresponding symmetric5.
C256 offsets use fewer bytes than C128 with nearly identical errors here.

The observations characterize source reconstruction only, not integer receiving
outputs, modified-network quality or hardware efficiency. Dynamic offset/sum
corrections, conservative range acquisition, causal buffers and physical
transactions remain costs. All180 packed payload/header/error traces are saved.

## Lossless sign-storage eligibility — 5 December 2026

On the same eighteen native pre-GRN operands, the
[bound-derived format](../../reports/2026-12-05-bound-source-storage.md) preserves
all current codes/scales exactly, verified by an independent bit parser over
72 actual packed cases. With declared lower bound −0.25, the source exponent
alone identifies nonnegative codes that fit one fewer unsigned storage bit.

Summed representation savings are 16.0849/2.6813/0.0547/−0.0067% at source
4/5/6/8 bits. The condition already reaches every nonnegative group in these
codes; tighter minima cannot improve this admission rule on this capture.
Count-only signed-width32 and base-delta32 controls are smaller at every width,
but their implementation costs were not measured. The 4-bit quantizer has no
new whole-network quality validation. Finite captured bounds do not certify
arbitrary GELU hardware approximations or tensors after later graph operations.
This is a limited storage component, not evidence for a new energy optimization.


## Both-MLP low-bit extension controls — 6 December 2026

The [whole-model follow-up](../../reports/2026-12-06-lowbit-extension-vision.md)
changes all36 MLP linears (93.40745% of mathematical matrix/conv MACs), with
identical W8 and real CPU INT8/INT32 K256 products across activation cases.
Two disjoint existing100-input sets give79/83 native correct,78/80 uniform5,
80/82 fixed overflow-budget8 and78/82 width-based budget16. Parameters were
unchanged between sets; images were used in older research, not globally unseen.
Budget8 gains two and loses no correct answers versus uniform5 on each set,
while its mean logit error is larger. This is not a population accuracy claim.

The strong uniform5 LOW4/extension inventory already saves16.64% over dense5.
Adaptivity adds only0.47–0.48% byte reduction for budget8, with36.5–37.1% fewer
diagnostic repair products and3.80–3.83% extra encoding visits. No packets,
physical traffic, target throughput or energy were measured. A fused native5
multiplier with equivalent gating is a necessary comparator. These are useful
components and limits, not an established thesis-level optimization.

In the first100 trace, fc1 carries20% of source values but approximately74% of
repair opportunities; fc2 carries80% of source values. Thus source byte cost
and receiving correction work favor different projections. Both compact raw
reports/logits, pilot, audits, prespecification and logs are retained; no full
activation or duplicate weight copy is saved. Original outputs restore exactly.


## Live microgroup folding and nonbinary-scale control — 6 December 2026

The [format follow-up](../../reports/2026-12-06-microscale-source-controls.md)
reuses all36MLPs, fixedW8 and actual grouped integer products. Containing-POT
E2M1/G32 folds93.77% of current K256 groups exactly into INT8, with direct8
from held original inputs for the rest. It gives79 correct/94 native agreement
on the existing100 images, versus78/93 for POT5 and80/96 for standard direct
linear5 with current FP32 scales. Mean logit errors are0.234833/0.314042/0.213081.
This is not a new holdout or population accuracy claim.

FP4G32 uses603.223MB proposed source layout versus594.176MB for linear5, and
adds7.94% encoding visits due to fallback. Linear5 instead requires an explicit
source-step multiplication at each valid receiving output; no equal hardware
scale cost is assumed. All modes preserve one integer product per K256 group.
Layout/CPU counts do not measure array timing, energy or physical traffic.

Folding failures are strongly asymmetric:13 of1572900 fc1 groups,335986 of
3822000 fc2 groups. These capture characteristics are saved as observations,
not used as calibrated layer rules. Codebook/scale type, source-byte cost and
receiving fanout remain different axes. All reports/logits/counters/audits/logs
are retained compactly; no source or checkpoint duplicate is stored.

### Live integer microfactors, 6 December 2026

A current K256 binary anchor and integer factors per G32 enable a compact
E2M1 source representation with one ordinary INT8 receiving product. On two
disjoint but reused exploratory100-image sets, nearest factors reduce complete
model logit relative L2 from 0.2131/0.2042 for direct FP32-scale linear5 to
0.1822/0.1787, with about 5% smaller proposed source inventories. Correct counts
are 79/84 versus 80/82 for linear5, so aggregate error does not guarantee every
prediction. Both MLP projections change in 36 layers (93.4% of mathematical MACs).

Clipped extrema occur in about 48.35% of microgroups; this is not rare-outlier
repair. Fully zero groups are only about 0.01%, weakening whole-group zero-gating
here. Factors, comparison costs, valid/padded counters and both factor rules
are retained in the [report](../../reports/2026-12-06-integer-microscale-vision.md)
and [evidence](../../reports/statistics/2026-12-06-integer-microscale-vision/README.md).
The family is established; no target energy or narrow-core implementation is
claimed. Later hidden sources differ between policies, so their group-count
differences alone do not identify a causal quantizer effect.
## Retained source rows versus original invocation — 11 December 2026

Metadata-only reinspection of the two source archives behind the
[complete-output input manifest](../../reports/statistics/2026-12-11-full-output-inputs/manifest.json)
establishes complete source matrices of **784x768** and **9216x768** for
`stages.1.blocks.0.mlp.fc2`. Their authenticated original reports record source
shapes `[1,28,28,768]` and `[1,96,96,768]`, with complete output width192.
The December11 diagnostic capsule selects only128 rows from each. The original
archives retain the wider sources; no new model run or download is needed to
recover those particular inputs while the archives remain available.

Report and archive SHA256 values match the committed manifest. The older
capture's `matrix_shape` ends in128 because it retained a weight/output panel;
its `full_output_shape` ends in192. Neither dimension should be confused with
the physical N128 array or a full-model workload law. This new metadata does
not retroactively turn selected128-row quality measurements into invocation
measurements, and it does not change the P2 observation-OFF result in the
current panel/geometry screens.
