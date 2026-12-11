# SANA-Sprint0.6B

[Static operator boundaries](../../reports/2026-12-11-static-operator-scope.md)
record both SiLU locations around depthwise convolution and distinguish
self-attention's ReLU feature map. This adds no model or quality measurement.

## Linear-attention core versus projections — 9 December

The [saved geometry comparison](../../reports/2026-12-09-positive-attention-scope.md)
separates the two context/readout products from dense projections. At 1024 px,
the core is 0.3888% of recorded denoiser matrix/conv MACs; its padded issue share
against core plus Linear/dense-1×1 projections is 1.5666% for BF16 and 2.1367%
for one-byte geometry. The latter is not a measured quantized-quality result.

Head dimension 32 leaves contraction underfill even with one-byte inputs.
The appended normalization channel participates in both products; transposed
orientations and their layout costs require separate treatment. Small MAC or
issue fractions alone do not measure energy. These two shapes of one checkpoint
do not establish the scope of every linear-attention or video architecture.

## Weight reuse and small-row conditioning — 9 December

The [saved-geometry screen](../../reports/2026-12-09-weight-reuse-opportunity.md)
separates logical tensor traffic from padded matrix input/return traffic.
For four compatible requests, the 1024 profile gives 24.1922% logical versus
3.7707% resident-panel payload reduction in the declared BF16 ledgers; these
fractions have different denominators and are not energy measurements.

Five recorded M <= 4 linear calls account for 3.5862% of linear weight elements
but only 0.001999% of denoiser MACs. Small compute share alone does not determine
their energy significance or prove that their outputs can be cached. The 256
and 1024 shape cases remain separate. No new generation or quality test ran.

## Matched-input fidelity and native SCM controls — 9 December

The [matched-input study](../../reports/2026-12-09-sana-matched-fidelity.md)
retains two seeds at native two/four-step schedules. Activation-only current
INT8/INT4 reconstruction changes 289 Linear/dense1×1 inputs while BF16 arithmetic
and weights remain unchanged. The high-return probe preserves every native
trajectory, and sampler-only replay matches all 12 inputs/four final latents
bit for bit without loading weights.

On four steps, every measured interpolation anchor worsens local prediction.
The geometry-selected clean-latent RMSE ratio is 98.16–105.85 for A8 and 8.51–9.28
for A4; keeping the previous full residual also worsens it. SCM redraws noise,
so these cases do not establish deterministic-ODE smoothness or reject other
samplers. All raw observations, 6936 quantizer records, controls and the first
campaign's failed-prefix status are preserved. No changed-state rollout,
decoded-image quality, native integer speed or NPU energy is measured here.

2025 text-conditioned few-step diffusion model. This profile covers its denoiser only: linear/cross attention, pointwise channel mixing and depthwise spatial processing. Text encoding and VAE decoding are excluded.

- Source: [paper](https://arxiv.org/abs/2503.09641v1).
- Checkpoint/configuration: `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` at `aa76e7f4f4928f378716b6716a2130fba3caf5b1`.
- Profile input: 1024×1024 image, batch1;32×32 latent;300 text tokens.
- Parameters in this scope: 593,501,216; hypothetical BF16 parameter storage: 1,187,002,432 bytes. This excludes buffers, activations, workspace and additional encoded copies.
- Evidence: meta-device shape execution, without numerical pretrained weights.

| Measured shape statistic | Value |
|---|---:|
| Matrix and convolution MACs | 560,745,676,800 |
| Dense linear +1×1-convolution MAC share | 95.8119% |
| Spatial-convolution MAC share | 0.2651% |
| Depthwise MAC share | 0.2651% |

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

[Preserved scientific statistics](../../reports/statistics/2026-11-23/models.md#sana-sprint-06b)
include the complete dated records available at this snapshot, including earlier
exploratory runs. Consult their original conditions and source status.

## Complete cold-prompt request

The [complete component profile](pipeline-geometry-2026-11-23.json) counts one
300-token prompt encoding, two denoiser calls and one1024×1024 image decode.
Every component agrees with an independent Torch dispatch FLOP count.

| Component | Request MACs | Share of matrix/convolution MACs |
|---|---:|---:|
| Gemma2 prompt encoder | 616,867,468,800 | 10.4154% |
| SANA denoiser, two calls | 1,121,491,353,600 | 18.9356% |
| DC-AE image decoder | 4,184,305,827,840 | 70.6490% |

Spatial convolutions contribute62.2204% of this complete-request denominator.
The earlier0.2651% spatial share concerns the denoiser only. These are not
energy shares. Encoder lookup/vector work, tokenization, scheduling, memory
and masked-kernel work elision need separate accounting; cached prompts or
other step counts change the request balance. The text shape path uses FP32
CPU-fake eager attention; decoder/denoiser use BF16 meta tensors. Numerical
weights/quality are not evaluated by this profile.

[Extended numerical and schedule evidence](../../reports/statistics/2026-11-23-adaptive/README.md)
retains all moment/cohort/phase-trace comparisons, including unfavorable results.
See the separate [DC-AE decoder card](../dc-ae-sana-decoder/README.md).

[Exact-input decoder feedback results](../../reports/2026-11-23-decoder-feedback.md)
cover eight1024px outputs, BF16/INT8 weights, INT4/INT8 activations and a causal
row-statistic controller ablation. Full JSON statistics are archived; pixel
fidelity and MAC coverage do not establish generation quality or energy.

[Resize folding and source-placement results](../../reports/2026-11-23-resize-folding.md)
validate the known nearest-neighbor transformation, coefficient precision and
conversion before duplication, with complete per-branch statistics. Dense MAC
reductions and pixel fidelity remain distinct from hardware energy/task quality.

[Joint precision/transform and complete Winograd study](../../reports/2026-11-24-winograd.md)
compares native rounding, one-axis lowering, FP8 controls, producer support and
mixed BF16/F2/F4 execution on five reused decoder conditions. The shape-only
mixed controls improve all four follow-up pixel-MSE comparisons and issue17.66%
fewer input vectors than their uniform eight-bit F2 controls. This is not a
hardware-energy or population-level generation-quality result. All full output
arrays, coefficient/format metadata and unfavorable cases are archived.


## Conditional bank-read geometry

The [four-decoder bank model](../../reports/statistics/2026-12-02-decoder-banked-feeder) records all layouts/packing cases from the pinned geometry. These address-only phase counts do not measure numerical quality, traffic, latency or energy.


## Causal last-projection operands and numerical bounds

The [2026-12-02 preserved probe](../../reports/statistics/2026-12-02-sana-causal-projection-risk)
captures all28 blocks over the official two-step1024 trajectory, with16 rows per
invocation. Hooked/unhooked native latent bytes and310 original/portable arrays
match. Fixed W8/POT weight preparation is data-independent; the policy sees only
current activation scales, residual gates, known carried-residual norms and fixed
weight metadata before multiplication.

Across8064 sampled N128 output panels, a local5% residual-relative budget admits
2413 panels under a finite-RNG stochastic bound, versus90 under a deterministic
source-error norm bound. Entire-row stochastic acceptance is145/896;751 rows
still require BF16 for another panel. The probability contract and deterministic
worst-case contract differ. No quantized complete-generator/task-quality result
is provided by this operand probe; eight random realizations do not verify its
rare-failure probability.

All56 observed last-projection shapes match the complete component profile:
190.254G MACs,16.964% of denoiser work and3.2123% of the complete cold-prompt
request. MAC coverage is not an energy fraction. Mixed-panel acceptance does not
automatically reduce source writes or storage; proposed INT8K256/N128 execution,
format switches, RNG and K-sum retention require separate cost validation.

The independent NumPy/stdlib audit and fresh-restoration replay check28 weights,
448 realizations and20,643,840 source-code values. Numerical arrays, realized
codes, source/checkpoint hashes, weaker controls and exact local weight-restoration
instructions accompany the capsule. The carried residual and all future modified
states must be recomputed in a later complete-model intervention.


## Raw BF16 frontend controls before memory claims

The [matched frontend study](../../reports/2026-12-06-raw-winograd-frontends.md)
checks the same 48 frozen decoder operator cases. BF16 intermediate transforms
retain pooled local L2 norms near the FP32 post-A8/W8 control, with measured
per-layer variation. Direct rematerialization trades state for additions;
reciprocal encoding has explicit halfway-code differences. Independent arithmetic
checks all product/output fingerprints and compact statistics. Include these
strong raw-source controls in finite-memory comparisons; local operator errors
and logical widths do not establish complete-network quality or hardware energy.


## Coupled frontend and result-retention controls

The [six-versus-twelve-plane geometry study](../../reports/2026-12-06-six-vs-twelve-retention.md)
uses the verified receiver to strengthen raw-source schedules. On1024px C128
shapes, the declared minimum-context uniform grid uses399 rather than798 cohorts;
this changes context actions, not matrix work or proven energy. Im2col placement
changes several other frontiers. Full-input/output/weight residency remains a
separate streaming/spill problem.

The [direct coordinate-row control](../../reports/2026-12-06-raw-coordinate-stream.md)
checks17.89M codes/steps on the same48 frozen cases with no M-sized producer
code cache. It trades more source transformations for bounded row state. Downstream
scale retention, input backpressure, weights and result arenas remain charged.
These are controls for joint scheduling, not new complete-model quality results.


## Ragged affine projections on complete modified trajectories

The [2026-12-07 comparison](../../reports/2026-12-07-sana-ragged-affine.md)
closes the native byte gate for the complete two-step1024 trajectory and all56
historical operand samples. Nine fixed last-FFN controls run every spatial row;
all other denoiser operators remain native. A fresh process exactly repeats
ordinary A9 and the unfavorable A8 valid-lane mean control.

K2880 leaves64 active lanes in the last K256 group. Including zero padding in
the mean dilutes repair; using only valid lanes restores the intended centroid
but does not guarantee lower network error. Reference A8 valid-mean raises final
latent relative L2 from4.4256% to7.8024% despite slightly better frozen local
error. Plain A9 gives2.7996%, reference A9 valid-mean3.3974%, and FP32-range
A9 valid-mean2.4225%. Range adaptation therefore has no universal improvement
across this model and LTX. All variants and per-step statistics are retained.

This supersedes only the earlier statement that complete denoiser interventions
were still absent; it does not supply decoded-image quality, a learned policy,
physical sparse-HIGH execution, packed-memory savings or energy. Final-FFN MAC
coverage remains16.964% of the denoiser and3.2123% of a cold request. No new model
or tensor copies were written; text encoding and denoising load sequentially.


## Executed sparse HIGH with unchanged trajectories

The [2026-12-07 receiver study](../../reports/2026-12-07-sparse-high-receivers.md)
executes sparse weight-row sums and dense HIGH fallback, retaining the exact
ordinary A9 and FP32-range mean-repaired trajectories. All56 full modified
projection outputs, intermediate-state metrics and final latent bytes match
the dense paths. Native historical and repeat gates also pass.

The full FFN trace has9.64–9.65% fewer array vectors at fixed9bit codes, but
adds about2.73M sparse W-row reads and0.59M complement SUMW vector uses. These
are separate hardware demands, not energy savings. Tail-support masking is
correct but saves no further dense HIGH vectors in these cases. No new models
or tensor copies were created. Decoded-image quality and physical memory/
vector/result service remain unevaluated.

## Native decoding of modified denoising outputs — 8 December

The [decoded-image follow-up](../../reports/2026-12-08-sana-decoded-quality.md)
reproduces all historical projection/trajectory identities before decoding at
1024×1024 with the unchanged native BF16 VAE. Raw/pixel native repeats are exact.
Pixel PSNR to native generation is 37.8928dB for A8, 42.0813dB for A9 and
43.0588dB for A9 with FP32 range plus valid-lane mean correction. The last
comparison combines two numerical changes, not isolated mean repair.

One component-wise statistic does not order overall fidelity: A8 has a larger
unchanged-pixel fraction than A9 despite worse MSE; FP32/mean improves MSE and
the extreme tail but worsens the 99th percentile against A9. One prompt/seed
does not establish semantic quality, population robustness or target energy.
This adds decoded-output evidence to the earlier latent-only studies. Models
load sequentially; only statistics persist, with no new downloads or images.

## Stronger ordinary integer-center control — 8 December

The [fused-center receiver](../../reports/2026-12-08-fused-integer-center.md)
preserves ordinary A9's complete trajectory while removing 588,204 additional
complement additions/SUMW vector uses. It pays 65,356 source-center scalar
updates reused across output panels. All matrix vectors, sparse weight-row reads
and the original affine-center correction remain. The FP32/mean trajectory also
repeats exactly, using its unchanged floating-offset path and gaining zero from
this integer fusion. These are service counts, not measured energy savings.

## Current-source byte windows — 8 December

The [exact-window study](../../reports/2026-12-08-affine9-byte-windows.md)
executes current-zero-point/middle windows without changing the existing A9
grid. Both complete ordinary and FP32-range/valid-mean trajectories preserve
all historical projection/source identities and final latents. No decoder or
new prompt is run; the earlier decoded-output population remains one example.

Against a separately executed stronger binary16 control, ordinary header8
reduces total LOW+HIGH vectors by12.87% and sparse W-row reads by4.10%.
Compared with the older binary4 control, however, sparse W-row reads rise
from2.73M to19.11M. Counter, sign, retention and port costs remain explicit.
The conditional gain is not a measured energy reduction, and the final-FFN
coverage remains16.964% of denoiser MACs/3.2123% of cold-request MACs.


## Exact packet transport and capacity-sensitive reuse

The [packet-backed full request and paid service screen](../../reports/2026-12-08-packet-storage-and-service.md)
preserve every earlier A9 trajectory identity across all56 last-FFN calls.
All5376 contexts/all17 compact formats are checked; only header8 is actually
forwarded. This does not change the earlier2.7996% latent difference or establish
new generation-quality acceptance.

Header8 uses706,500 continuous256-byte transfers versus721,683 for binary16,
but individually aligned rows use1,324,288 transfers for all three storage
controls. The largest12.87% reduction of service floors needs additional W
ports, vector units and fused retirement; common-port materialization has no
improvement. Current packet sizes can remove weight reloads near buffer-capacity
thresholds, but metadata placement and stronger packed/binary controls often
erase this effect. Complete curves and unfavorable conditions are preserved.
A subsequent same-format weight-stationary comparison rejects the batch-reload
benefit for these shapes: all M partials for one N128 panel fit RESULT, so each
K/N weight bank can serve all rows with one load and identical source replay.
All9792 comparable capacity/format aggregates are weakly dominated in these
counts. Larger M/smaller RESULT need a new comparison. These are logical
traffic/capacity bounds, not hardware time or energy. Final-FFN
coverage remains16.964% of denoiser MACs and3.2123% of the cold-request MACs.

## Late-query source storage — 9 December

The [query-storage study](../../reports/2026-12-09-bf16-query-storage.md) reuses
56 last-FFN captures, each with sixteen saved rows and 2880 BF16 source
channels. A nominal 256-value storage cell leaves a 64-value row tail; it is
serialized at its actual length. These are stored locations from the existing
trajectory, not a new whole-model population.

The base query window uses 3,709,440 bytes at group 32 against 4,041,492 for
the optimistic lossless control. Supporting half-range INT8 queries with actual
indexes increases storage to 3,981,821 bytes. Two extra FP32 moments per group-32
cell instead exceed that lossless control. These observations concern source
representation and admitted integer-query equality, not generation quality,
complete-model traffic or chip energy.

## Gated FFN storage and spatial fusion — 9 December

The [GLUMBConv comparison](../../reports/2026-12-09-glu-storage-residency.md)
checks the actual PW → SiLU → DW → GLU → PW order with shared finite buffers.
At 1024 tokens, partial MRU caching is substantially stronger than LRU; a
three-stripe RAW fusion control eliminates gated general-memory writes but
repeats weights and expansion halos. At 64 tokens, RAW already retains the
intermediate, so low-bit storage yields no extra general-memory saving.

For 896 existing sampled rows, G64/POT six-bit storage has 1.0103% median and
5.4397% maximum local gated-residual relative error; four bits reach 17.3353%
maximum. These are local offline diagnostics, not generation-quality scores
or hardware arithmetic certificates. Low-bit storage keeps BF16 matrix geometry
and fixed FP32 returns; repeated decoding must be paid. All signed errors,
per-row distributions and unfavorable controls are retained.

## Progressive Winograd reuse — 9 December

The [product-refinement study](../../reports/2026-12-09-winograd-product-refinement.md)
reuses 48 saved decoder operators / 768 output regions. Common canonical
weights permit approximate F4-to-F2 product reconstruction, with a favorable
coefficient-16 corner, but strict reference-based fallback needs more modeled
K128/N128 vectors than always-F2. A relaxed INT8 point saves only 1328 of
524,288 vectors before extra costs. This staged route is parked for this scope.
The corpus also contains a concrete FP64-transform association witness that
changes an integer code; both initial and explicitly ordered versions and
the failed audit history are retained. No new network execution or downloads.
## Source ownership in current precision-decision screens — 11 December 2026

The six current selected source archives at blocks0/14/27 and two captured
steps contain **16x2880** values each, as verified from their NPY headers.
The authenticated [original capture report](../../reports/statistics/2026-12-11-paired-invocation-scope/capture-report.json)
instead records the actual convolution source `[1,2880,32,32]`, corresponding
to **1024 matrix rows**. The
[complete-output input manifest](../../reports/statistics/2026-12-11-full-output-inputs/manifest.json)
binds both the original report and selected archive identities.

Preparation may be priced under an explicitly declared M1024 reuse scenario,
but only the selected16 rows have numerical observations in these archives.
The other63 row groups cannot be cloned, counted as independent samples or
assigned the observed group's precision decisions. Whole-invocation quality
would require an actual complete source and the appropriate statistical law.
