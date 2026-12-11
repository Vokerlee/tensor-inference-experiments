# LTX-Video 0.9.7 transformer: sampled receiver arithmetic

[Static operator boundaries](../../reports/2026-12-11-static-operator-scope.md)
separate Q/K RMSNorm from the first FFN projection/tanh-GELU boundary in the
installed source. No new numerical or model execution is implied.

[Normalization domains](../../reports/2026-12-11-static-operator-scope.md#normalization-domains-and-sampled-matrix-panels)
follow the full projection width in the inspected across-head Q/K path.
The saved attention-output/FFN panels are different operators and do not
establish error attenuation by Q/K normalization.

[Finite coupling and codec costs](../../reports/2026-12-10-coupled-codec.md)
reuse the same twelve paired captures without loading weights. A covariance-
credit FP8 controller saves only0.028–0.053% aligned source-container bytes
after a pre-coin local RNE-error guard, across two fixed scale modes/four pilot
seeds. Unguarded savings remain below0.621% and worsen the local expected error.
Allcontrols use the same temporal/cross-branch codec. The physical decoded
array interface and full-network quality remain unmodified/unmeasured.

[Paired-rounding support](../../reports/2026-12-09-paired-rounding-reuse.md)
uses twelve existing nine-frame/256-square operands with aligned CFG branches.
RNE already supplies4096 K256-vector hits among61440pairs. Even a free ideal
coupling preserving product SR marginals adds at most0.1264/0.1271% of the
strong baseline issue count under separate/shared POT scales. This is a
conditional source-reuse ceiling for those inputs; scalar matches, memory
codecs and other joint laws have different scopes. No model or task rerun.

The [weight-reuse screen](../../reports/2026-12-09-weight-reuse-opportunity.md)
uses existing full projection geometries, including M=7392/14784 at 161 frames
and 512x704. Four-request pooling changes resident-panel payload by 0/0.0713%
for the three final-projection families. Retaining weights across all row
strips is a separate alternative with general-memory partial spills; its
declared BF16 price boundary is 129.9375 programming-energy units per general-
memory unit per byte. Unknown hardware prices prevent selecting an energy
winner. Small clips give much larger payload opportunities and must not be
substituted for the large-video case. No new model execution was performed.

[Prefix retention before result return](../../reports/2026-12-08-ltx-deferred-return.md)
uses the earlier four-row integer-partial sample, not the later contiguous
capture. It preserves ordered FP32 words while reducing returns from122,880
to3,278 with an eight-position integer alignment limit. Ordinary near-core
FP32 needs3,072 returns and explains the large benefit of retention; compact
FP32 needs3,260. Finite queues and packet-header bandwidth change the service
comparison. These are conditional interface models, not energy measurements.
For the sampled static shapes, a verified two-byte tag is a stronger framing
control than the initial eight-byte sensitivity: at offered5/update4/FIFO4
and a one-byte control link, shift8 needs31,222 abstract opportunities versus
30,816 for ordinary near-core FP32. Compact tags preserve all packet decisions;
they do not establish an integer-retention or end-to-end energy advantage.

[Wider deadband holds](../../reports/2026-12-08-ltx-hysteresis.md) reduce modeled
operand changes beyond the nearest-tie rule while increasing source error.
At eight bits and a .75-step cap, changes fall8.03% and source SSE rises17.55%.
An offline ordinary2–8-bit cohort allocation covers most of the measured
opportunity. This does not establish a live width selector or model quality;
the complete error/work curves and unfavorable controls are retained.

[Nearest-tie operand holds](../../reports/2026-12-08-ltx-tie-holds.md) reuse the
twelve contiguous calls with separately matched current POT grids. Keeping
source squared errors unchanged reduces nonzero operand-change events by
0.73% at eight bits; even an offline nearest-choice optimum reaches only1.14%
within the declared sixteen-row resets. Natural holds across zero bypass
belong to the baseline. This small event increment is not a matrix-call,
receiving-quality or hardware-energy result.

[Contiguous source-code differences](../../reports/2026-12-08-ltx-code-deltas.md)
reuse twelve old calls at blocks0/23/47, steps0/49, with128tokens perCFGbranch.
Beyond lossless sixteen-value raw width/mask compression, exact deltas save
14.77% container capacity including a smaller two-bit baseline mode format.
Attention-output and FFN projections differ; this is one short clip, no changed
trajectory or energy measurement. Source reconstruction can share work across
N panels; a finite decoding/memory schedule remains unproved.

The [ordinary integer-center fusion](../../reports/2026-12-08-fused-integer-center.md)
preserves every existing frozen receiver identity and eliminates 226 additional
complement additions/SUMW uses for the twelve-call A9/limit4 subset. Sparse W-row
reads remain 136,992 and matrix work is unchanged. This small LTX count contrasts
with the larger SANA opportunity; it is not a full-video or energy result.

Checkpoint: `Lightricks/LTX-Video-0.9.7-dev`, revision
`2101082f5eb5540770a2df43747feadb6f69b889`; 48 transformer blocks.
The original byte-repeated native capture used 161 frames at 512×704,
50 denoising steps, guidance 3.0 and seed 382711. Configuration provenance is
[retained separately](../../reports/statistics/2026-12-04-integer-partial-codec-recheck/README.md).
The current codec experiment reuses sampled arrays; it does not rerun this
complete generation or load model weights.

Four projections, in the first and last blocks, cover self-attention output
and FFN output (the `ff.net.2` contraction). Three invocations at steps 0, 24 and 49 contribute four sampled
rows per projection. The self-attention receiver has K=4096, N=4096; the
FFN receiver has K=16384, N=4096. Both use a proposed K256/N128 INT8/POT
reference. Their reductions therefore contain 16 and 64 K groups respectively. RNE and one stochastic-rounding draw
are distinct arithmetic controls, not independent prompts.

In this capture, 76–93% of self-attention-output partial vectors and 98–100%
of FFN-output vectors fit signed INT16. This is a property of the sampled
quantized dot products and scales, not a universal transformer rule or a
whole-model operator-energy distribution. No partial vector is all zero.

[Lossless INT16/INT24 storage](../../reports/2026-12-04-lossless-integer-partials.md)
retains exact integer, FP32 rescale/ascending-K and BF16-store bytes. Packed
bytes fall 31.31% versus fixed INT24; separate 64-byte alignment limits that
to 15.43%. A fixed FP32 output port, required partial lifetimes, bank layout
and codec throughput can change the hardware outcome. Keep this transformer
card separate from the [decoder profile](../ltx-video-097-decoder/README.md).

[Bank-layout replay](../../reports/2026-12-04-partial-bank-layout.md) preserves
all sampled arithmetic but exposes allocation sensitivity: continuous packing
uses 32.43 MB including metadata, versus 47.44 MB for fixed INT24; assigning
a full 512-byte bank word to every vector removes the advantage. The four-row
candidate traversals are not observed full-layer hardware traces. Near-core
accumulation that avoids storing partials remains a stronger comparator.

[Exact recurrent FP32 slab storage](../../reports/2026-12-04-exact-accumulator-feedback.md)
preserves every tested prefix in a separate feedback experiment. On these
selected rows, 29,856 of 29,952 nonterminal four-vector states fit INT24 on
the proposed POT grid. Charged 16-byte control accesses give 24.14% less
feedback traffic; uncoalesced 512-byte control accesses erase the gain.
A synthetic nonbinary-rescale stress falls back entirely. This is neither
a full-layer hardware trace nor evidence of full-network quantization quality.

[Metadata-cache replay](../../reports/2026-12-04-accumulator-metadata-locality.md)
shows why the access assumption matters: the sample's entire 512-byte control
working set can remain resident across K steps. Modeled original feedback
then falls 24.91%. Synthetic expansion with conflicting access removes the
gain; sufficient cache or sequential coalescing retains it. Expanded records
are repeated samples, not additional measured network rows.

[Bounded fourth-word exception tiers](../../reports/2026-12-04-pooled-accumulator-capacity.md)
reduce the sample's proposed fast resident reservation from 65,536 raw data
bytes to 50,824 bytes with two fast slots, including control/free-index storage
but excluding staging. Another 15,360 bytes are reserved in a secondary tier.
Original samples need no secondary feedback in that configuration; an all-raw
stress does. Global data reservation is unchanged and hardware costs remain
unmeasured. Full-row coverage and operand-retention alternatives are still needed.

[Full receiver geometry and residency](../../reports/2026-12-04-full-receiver-residency.md)
preserve the exact original native-capture metadata. Inputs are
(2,7392,4096)/(2,7392,16384), so flattening gives 14,784 rows; the codec's four
sampled rows do not represent the full working set. Conditional WS schedules
separate backing fetches, internal weight programming and accumulator accesses.
All 384 cases and 91 deduplicated traces are retained, including stronger MIN
reuse bounds and unfavorable small-tile programming costs. This shape study
does not execute a quantized complete network or measure target energy.

## Separate compact source-format sample

The [source-format comparison](../../reports/2026-12-06-microscale-generative-sources.md)
uses another native capture:9 frames,256×256,50 steps, guidance3.0, seed247019.
All48 blocks contribute self-attention-output and FFN-output samples at three
steps, for288 calls. Four sampled rows per call remain a sparse sample, not
a full working-set or independent-prompt evaluation. Its source-only format
results must not be substituted for complete modified-generator task quality.

[Exact selector-activity replay](../../reports/2026-12-06-coincident-lattice-scores.md)
finds coincident candidates at34.56% of self-attention scalar positions and51.52%
of FFN positions, including nonzero values. Nevertheless, every128-lane score
packet is active in both cohorts. Inactivity in32-lane packets is only0.076%
and1.986%. These logical packets are not hardware transaction traces. The
observation supports separate scalar and block gating accounts; it does not
establish an energy saving or a new generator-quality measurement.

## Shared affine half-step sources — 7 December

The [paired source comparison](../../reports/2026-12-07-shared-affine-portability.md)
reuses288 native projection captures with one globally fixed degree4 rule.
For last-FFN inputs, pooled source SSE falls19.57% against the previous two-DIV
hybrid; self-attention-output source SSE rises1.56%. HIGH entries decrease
in both roles, but FFN affine-offset rows increase13,397 to27,119 before
4096-output fanout. Original source and affine8 identities/errors reproduce;
independent direct queries audit every group. No receiving products, changed
trajectory, causal range prediction, task quality or energy are tested.

## Bounded actual-weight precision comparison — 7 December

The [twelve-call receiver study](../../reports/2026-12-07-bounded-ltx-refinement.md)
streams blocks0/23/47 at steps0/49 for attention/FFN and verifies six complete
native weight hashes. All original source identities and five-case outputs
reproduce. The shared one-normalization policy reduces FFN pre-store SSE64.26%
versus the old hybrid, but attention SSE worsens0.79%; an individual FFN case
also worsens. U8 affine8 is bit-equivalent and retains nonzero offsets in FFN.

A stronger established uniform affine9 control gives FFN SSE24.8849 versus
34.6312 shared, but uses18,208 additional HIGH vectors,67,264 versus47,072 sparse
steps, and49,152 versus29,632 offsets. Fixed array egress rises34.49 versus25.17MB
for those sampled FFN projections. These are local demands, not full-call traffic
or hardware energy. All six policies and unfavorable cases remain archived.
Independent dense oracles verify1.18M output and47.19M integer words. Captured
gates and BF16/native discrepancies remain separate diagnostics; no generated
video or full trajectory is changed. The error-factor ablation below separates
the fixed-W8 contribution from the remaining activation/rounding error.

## Fixed-weight-grid error ablation — 7 December

The [same twelve-call factor ablation](../../reports/2026-12-07-ltx-error-factors.md)
keeps every W8 bank and actual policy output fixed. Shared-half-step FFN
remaining SSE falls83.476539 to21.419327 versus the old hybrid, a74.34%
reduction; the cross-term change accounts for only0.35% of the total-SSE gain.
The remainder includes activation quantization and FP32 retirement rounding.
One FFN case still worsens, while pooled attention remaining SSE worsens1.65%.

Under uniform affine9, fixed-W8 error is about80% of attention total SSE for
these sampled calls. Fixed receiving gates reverse the two uniform9 policies'
ranking through their cross terms, despite affine9's smaller remaining error.
Neither observation establishes a universal error floor or online controller.
An independent full-K decoded-W8 audit agrees on all scalar factors within
1.80e-12; all actual output/product chains reproduce. The two FP64 reference
summation orders have different hashes and are not claimed bit-identical.

## Endpoint-coded source refinement — 7 December

The [complete336-entry source screen](../../reports/2026-12-07-endpoint-refinement.md)
adds9,965 fine admissions among36,864 last-FFN source rows. Source SSE improves
33.88% over shared-half-step admission, while HIGH entries rise26,491 to55,922
and offsets27,119 to27,121. The current endpoint implementation additionally
pays10,416,000B of proposed carrier rereads, endpoint reductions and tail counts.
This is a numerical/work frontier, not an energy improvement. Attention adds
only eight admissions and improves source SSE0.16%, making it a weak target
for this extra mechanism. All original sources and selected queries verify;
receiving outputs and a cheaper header-derived endpoint implementation remain
to be checked. Coexisting HIGH/offset rows cannot use the old exclusive receiver.

## Header endpoints and actual receiver — 7 December

The [header/receiver study](../../reports/2026-12-07-header-endpoint-receiver.md)
reuses the existing lower-range quotient and adds one upper-header division
per source row. All336 original endpoint selections/errors match, with no
deferred carrier reread in the proposed same-pass schedule; ports and latency
are unverified. A signed receiver now supports sparse HIGH and an offset
together before FP32 scaling, without requiring native U8 execution.

On the twelve frozen real-weight calls, all six old policies reproduce.
All six FFN calls improve versus shared-half-step: pooled output SSE falls
34.631184 to28.654060, but sparse128 steps rise47,072 to80,192. Uniform affine9
is more accurate at24.884862 and requires18,208 extra HIGH array vectors.
Endpoint BF16/native SSE35.653536 is1.61% above affine9's35.087976. Different
local errors are not an equal-task energy comparison. Sampled array egress and
offset demand decrease against affine9 while sparse gathers increase.
Attention outputs are bit-identical to the old shared policy for these calls.
An independent audit matches every new output/product chain/metric/counter;
FP32 array-port compatibility, resident/streamed corrections and full-task
quality remain the next gates.

## Exact FP32 correction retirement — 7 December

The [FP32 port replay](../../reports/2026-12-07-fp32-retirement.md) preserves
every previous twelve-call record, including all partial/final hashes, six
old baselines, source fields, BF16/native/gate metrics and service counts.
The live correction path consumes and scales FP32 directly; I32 hashes are
offline diagnostics. Under the bounded K256 query contract, integer-valued
FP32 LOW, sparse HIGH and center*SUMW remain exactly representable. A correct
I8 LOW dot and canonical zero are explicit assumptions; neither native FP8
nor photonic arithmetic is certified by this numerical replay. The FFN
quality/work tradeoff and unpriced buffer/port/physical-energy limits remain.

## Recurrent state precision — 2026-12-07

The [twelve-call stored-state study](../../reports/2026-12-07-partial-state-storage.md)
reuses the same endpoint-refined products. FP16 halves logical feedback payload
with FFN pre-store SSE 32.272457 versus 28.654060 for FP32 state; BF16 reaches
231.080552 at the same width. Against older shared-input/FP32-state SSE
34.631184, FP16 looks better before store but final BF16/native SSE is about
1.06% worse. All metrics and cross terms are preserved, not only the favorable
comparison. Full-shape capacity can change M tiling under declared queues,
but four sampled rows do not validate native M256 service or full-task quality.

## Early state-header experiment — 2026-12-07

The [pre-product exponent study](../../reports/2026-12-07-early-partial-header.md)
reproduces all twelve actual-max scaled-FP16 final output hashes with zero
observed underflow. It uses current input headers, weight-only bounds and an
old-state maximum. Independent checks cover every new output and header/prefix
record. This is numerical feasibility, not latency/energy or full-task proof.
Ordinary FP16 needs no observer and remains a simpler successful control here.

## Encoded-envelope control — 2026-12-07

The [metadata-feedback study](../../reports/2026-12-07-metadata-state-envelope.md)
removes old FP32 scale observations while preserving all twelve early-scaled
output hashes. It pays post-encode narrow reductions and four-byte headers.
Inline RESULT headers allow252 rather than256 rows at the zero-queue boundary;
ARG placement requires an explicit path. Plain FP16 is still a simpler successful
control, so this branch is parked pending a real range/service benefit.

## Strong crossed source/state control — 2026-12-07

[Uniform affine9 plus plain FP16](../../reports/2026-12-07-affine9-state-control.md)
improves matched-state pre-store SSE over endpoint-selective/FP16 by11.78% for
FFN and36.56% for attention output, with better final BF16/native SSE too. It
also needs18,208/12,032 additional HIGH-array vectors. Both use identical
feedback bytes; generic state compression is not a unique selective-source
benefit. Original sparse-kernel and independent state replay verify all
outputs/prefixes/work. Shared-half-step plus FP16 remains pending.

## Shared-query retention and source-error limits — 2026-12-07

The [compact-query study](../../reports/2026-12-07-compact-query-retention.md)
retains fine queries for 150/9,216 attention rows versus 19,706/36,864 last-FFN
rows on these frozen samples. Consequently, the same joint10 codec saves only
0.39% versus matched selective quarter12 storage for attention, but10.35% for
FFN, including the recorded directory/mode/zero bytes. Independently aligned
row transfers are unchanged. These are sample/representation properties,
not model-wide energy measurements. One extra fine FFN admission reduces
source SSE but worsens its receiving output; source error alone is insufficient.

## Correction-pattern context — 2026-12-07

The [INT16 cache screen](../../reports/2026-12-07-narrow-carry-cache.md)
treats captured `[sampled token, K group, K]` arrays as four-token streams at
one fixed weight group. K groups cannot be flattened into a reuse stream.
On these samples, the degree3 cache has 106 FFN hits versus 12,365 allocated
misses; narrower results do not repay fill traffic. This is a sample-local
limitation, not a prediction for a complete contiguous M128 token cohort.

## Consecutive tokens and sampling limits — 2026-12-07

The [complete-row study](../../reports/2026-12-07-contiguous-high-state.md)
captures native `[2,128,4096]` attention and `[2,128,16384]` FFN operands at
blocks0/23/47 and steps0/49. All48 previous sampled rows match bit for bit.
Keeping one block resident avoids loading the entire transformer; no new
checkpoint or model copy is needed.

At fixed affine9 precision, M128 live correction reuse removes5.23% of the
selected inputs' LOW+HIGH array vectors against the compensated direct
control. Individual attention cases range from0.07% to31.71%; FFN cases range
from1.14% to6.94%. These differences are properties of the measured block/step
and quantized representation, not a model-wide energy or quality result.
Four distant tokens substantially understate some local reuse opportunities.
State must reset at CFG, K-group and tile boundaries; retained registers,
observer traffic and seed latency still require hardware validation. The
longest observed dependency chain is127rows, relevant to approximate-backend
error validation. All contexts and weak cases remain in the evidence capsule.

The [service follow-up](../../reports/2026-12-07-high-service-frontier.md)
shows why fewer HIGH products alone do not establish lower latency. Compare
direct sparse limits0/1/2/4: a slow vector path can make the original limit4
control substantially weaker than an all-array route. Exact HIGH-mask matches
can instead share existing immutable FIFO products without a separate HIGH
arithmetic register or vector snapshots. LOW codes and row scales remain
independent; matching one bit plane does not imply matching complete tokens.
On the selected conditional M128 profiles, this reference path remains below
even the tested per-context direct-routing oracle, but bank/output ports,
observer cost and held-out selection remain unverified. Keep these execution
and representation properties separate from semantic token redundancy or
whole-network energy claims.

The [actual-weight follow-up](../../reports/2026-12-07-high-fifo-receiver.md)
checks all256 rows/fullK on the firstN128 panel of the same twelve inputs.
Six complete weight identities match;15,728,640 unique K-group integer words
and393,216 unique final FP32 words agree across direct thresholds and exact
references. Local W8/A9 error is0.146–0.781% versus the original-BF16 FP64
reference on these panels, with zero additional reuse error. This does not
measure whole-network generation quality. Return-read bandwidth and metadata
placement can erase apparent write savings; HIGH-operand retention and a
strong HIGH-before-LOW streaming baseline remain hardware design questions.

The [FIFO-free stream follow-up](../../reports/2026-12-07-tagged-high-stream.md)
now validates HIGH-before-LOW tags and values for both direct and reused
controls, preserving all prior firstN128 integer/final FP32 identities.
Across960 contexts,12.209% fewer all-array packets yield only0.0013–0.069%
lower illustrative isolated completion sums when a BF16 K256 row requires
two source beats. With prepared period1 sources and independent RESULT ports,
the corresponding reduction is8.076%; a shared port largely erases it.
These are conditional schedule properties of this capture, not chip timing,
model-wide energy or generator quality. Both controls avoid intermediate
product FIFOs and have identical final-partial RESULT transaction counts.

A [complete native step reentry](../../reports/statistics/2026-12-07-ltx-native-step-reentry/README.md)
now reproduces the saved after-step21 latent bit for bit from after-step20,
with all48 blocks, final projection, original CFG and full native Euler
schedule. Only one block plus common parameters remains resident; no new
activation/output archive is saved. This extends the earlier sparse-anchor
checks to a complete-step numerical reference on the same short clip/prompt.
It enables a later quantized intervention but does not yet measure quantized
network or generated-video quality.

### Complete-step precision and branch-coordinate controls

The [complete-step intervention study](../../reports/2026-12-07-ltx-affine-step-quality.md)
compares six paths on the same saved step21 input,9-frame256×256 clip and CFG3.
All48 blocks execute;96 attention-output/FFN-last projections change while other
operations remain native BF16. Native prediction/guidance/latent identities and
all weight-grid hashes agree between campaigns. General FP32 range scales are
used, rather than POT or offline-fitted activation scales.

A8/W8 and A9/W8 guided relative errors are3.66% and3.09%. The fixed established
mean–delta transform worsens A8 to4.47%, while slightly improving A9 to3.04%.
Latent errors remain only0.10–0.15%; they hide materially larger update errors.
The unquantized-source W8 control is2.93%, but is not a mathematical error floor.
This is one-step evidence, without decoded-video quality or hardware energy.

Independent-branch A9's full-depth modified execution has37,863 exact HIGH
repeats among983,040 source rows,3.85%, versus24.42% in the earlier limited native
sample. Timestep, depth and modified state differ, so no single cause is inferred.
All weak cases and per-projection statistics remain preserved. A source statistic
or local packet gain cannot be promoted to a model-wide energy/quality result.

### Unequal coordinate precision

The [unequal-coordinate follow-up](../../reports/2026-12-07-ltx-unequal-coordinate-quality.md)
retains a bitwise uniform9 control and both mixed8/9 allocations on the same
complete step. Mean9/delta8 gives2.94% guided error versus3.04% for uniform9,
with23.96% fewer logical array vectors and30.66% fewer sparse updates at direct
degree limit4. All four limits and optional exact reuse remain in the archive.
Mean8/delta9 gives4.30%, an unfavorable result. This is one-step evidence;
physical transfers, target energy and generated-video quality are unverified.

### Current-source mean correction

The [mean-bypass comparison](../../reports/2026-12-07-current-mean-bypass.md)
adds source/weight/joint fixed controls on all12 pinned local cases. Large
source-only gains concentrate in block0 FFN-last; most other local gains are
small, and weight-only correction sometimes hurts. Complete step21 source-only
repair changes guided errors from3.66% to3.43% at A8 and3.09% to2.74% at A9.
Only the96 selected projections change, not all model multiplications.

Folding repair into a floating-offset affine epilogue retains local error
norms within0.000291% relative change versus explicit repair; BF16 identities
still differ in23 of24 comparisons. Folded full-step quality, mean-observer
hardware, metadata traffic and energy remain unverified. These are adaptations
of established mean/affine ideas, without fitted activation calibration. Retain
all weak local outcomes and avoid treating the W8 source control as a floor.

### Folded arithmetic and FP32 source preparation

The [folded/range study](../../reports/2026-12-07-folded-mean-fp32-range.md)
retains two complete-step byte controls and every local/complete-step outcome.
Folded reference-grid A8/A9 guided errors are3.3561%/2.6959%; changing to declared
FP32 endpoint/reciprocal preparation gives3.3321%/2.9629%. Thus local receiving
norm changes below0.11% do not establish preservation of the full-step error.

Combining folded repair with mean9/delta8 gives2.9466% with the reference grid,
slightly worse than its earlier uncorrected2.9434%; the FP32-source combination
gives3.1629%. Preserve this non-additive interaction. Cheap source preparation
and floating-offset handling remain components needing cross-step/network,
full-trajectory and physical-cost validation. Range choice is live; precision
assignments here remain fixed controls, without per-network activation fitting.


## Executed sparse HIGH on historical receivers

The [2026-12-07 sparse receiver comparison](../../reports/2026-12-07-sparse-high-receivers.md)
checks12 pinned inputs, all256 captured rows/fullK/firstN128, across three
activation/offset controls and fixed sparse limits0/1/2/4. All FP32 outputs,
BF16 stores and code/offset/weight identities match dense execution; ordinary
A9 also matches the earlier CUDA receiving archive.

At limit4,122,880 LOW plus59,364 HIGH vectors replace245,760 dense plane vectors,
with136,992 sparse W-row reads and226 explicit complement SUMW vector uses.
This closes functional execution, not a target-chip timing or energy claim.
The earlier conditional service/queue study remains relevant: sparse reads,
vector throughput and shared ports can favor another threshold. No full LTX
trajectory was rerun for this backend, and no new models/tensor copies were made.

## Current-source byte-window controls — 8 December

The [exact-window receiver study](../../reports/2026-12-08-affine9-byte-windows.md)
preserves all pinned projection FP32/BF16 outputs and source/weight grids while
varying the current-source representation and sparse thresholds. Attention
output and final FFN behave differently: header8 improves the sampled attention
HIGH/weight-row counts against binary32, whereas matched FFN threshold8 has
only296 fewer HIGH vectors and1918 extra W-row reads. Larger binary thresholds
already capture most of the FFN opportunity. These are twelve frozen inputs,
not a new full LTX trajectory or video-quality/energy result; all weak outcomes
remain in the statistics capsule.


## Exact source-packet layout contrast

The [byte-packet transport study](../../reports/2026-12-08-packet-storage-and-service.md)
retains all256 captured rows for twelve attention/FFN operands and two affine9
grids. Ordinary attention header8 uses28,228 continuous256-byte transfers versus
28,377 for binary16; final-FFN header8 instead uses104,801 versus103,733, an
unfavorable result. Per-row256-byte alignment erases both byte-size differences.

These operand samples do not represent a complete modified-video trajectory.
Even the best additional-hardware service-floor comparison stays below0.935%
for attention and0.025% for FFN. Frozen SANA's16-row scope and complete SANA's
1024-row scope have different weight reuse; do not transfer their conditional
reuse results to the LTX matrices without full layout evidence.

## Late-query source storage — 9 December

The [query-storage study](../../reports/2026-12-09-bf16-query-storage.md) reuses
the twelve existing attention/FFN operands, with 256 captured rows per call.
Attention and FFN source distributions again favor different storage tradeoffs.
At group 32, indexed small-tail storage is 9,509,011 bytes for attention versus
9,322,832 for the optimistic lossless control, an unfavorable storage result.
Its coarse reads still use only the 9,043,968-byte base. FFN indexed storage
is 38,911,766 bytes versus 40,005,427 for the same control.

All admitted source queries and mixed-scale routed queries match their original
values. This does not evaluate a new clipping policy or modified video output.
Indexes, optional moments, access reuse and bank alignment must remain separate
costs; these twelve operands do not establish whole-transformer energy savings.
