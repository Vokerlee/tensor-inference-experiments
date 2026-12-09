# DC-AE decoder in SANA-Sprint0.6B

[Query-conditioned bitplane reads](../../reports/2026-12-09-query-bitplane-reads.md)
preserve all 40.3 million frozen queries but save only about 0.5% beyond packed
eleven-bit reads at 16–64-byte granularity, before paying two endpoint
conversions per value. POT9 continuation is needed at only 47,149 halfway
cases. Complete masks and transaction counts are retained; this does not
establish task quality, energy or a whole-image memory schedule.

[Exact local-scale controls](../../reports/2026-12-09-exact-local-scales.md)
find no exact INT8 merging of distinct active source scales in the saved
convolution queries. A historical nine-bit POT-compatible codec remains
cheaper than the eleven-bit arbitrary-scale window, with 2.21 times its
source reconstruction SSE here. These are different numerical contracts;
neither source SSE nor partition counts establish task quality or energy.

[Lane-composed filters](../../reports/2026-12-09-lane-composed-filters.md)
save only 96 further products for single-row cohorts and none for the larger
tested cohorts under common-fine-grid alignment. Explicit weight rebuilding
requires 213.3 times the avoided issue/return payload. The weak variant and
every cohort plan are preserved; alternative weight service is not evaluated.

[Bounded short-filter catalogue](../../reports/2026-12-09-bounded-filter-catalogue.md)
reproduces all 48 prior operators and row decisions from clean public source.
Forty additional entries save 899 products (0.206%) beyond the augmented menu,
but every adopted row adds three source additions per lane and a seventh output
contribution relative to direct execution. Complete statistics are retained;
the small increment is not an energy result.

[One-mixed-source filtering](../../reports/2026-12-09-single-mix-filters.md)
reuses 48 frozen operators from 24 decoder layers and two native input sets.
The added five-product realization saves 3,817 N128-weighted vectors,
0.863–0.865% beyond the specified strong menus, before guard/bank costs.
All row decisions and failures are preserved. No new model trajectory or
energy improvement is established; this is a small retained component.

[Current activation precision curve](../../reports/2026-12-08-current-activation-precision-curve.md)
keeps prepared W8 and FP16 state fixed in 24 ordinary convolutions on the saved
128 px crop. Pixel PSNR is 49.94/50.05 dB for original/stronger A8, 41.33 dB for
A6 and 30.52 dB for A4. These are current trajectory measurements, not semantic
quality thresholds or native lower-bit hardware performance.

[Finite mixed-return service](../../reports/2026-12-08-packed-component-service.md)
replays all existing current headers. Strict update/inverse service opportunities
fall 2.58–3.61% and raw-prefix read/write edges fall 40.37% at fixed cohorts.
Typed-state updates, conversions and inverse work remain. These declared
finite witnesses are separate from physical ports, model latency and energy.

[Exclusive packed-component execution](../../reports/2026-12-08-packed-components-receiver.md)
preserves all 24 layer input/output paths, final output words and canonical
activation-code/scale rows on the existing 128 px crop. Array/return vectors
fall 639,216 to 577,696 (9.62%), but valid MAC slots and useful requested weight
payload increase. This is a fixed-width execution control with unchanged range
observers, not a new quality, physical energy or timing result.

[Local pre-return aggregation](../../reports/2026-12-08-pre-return-execution.md)
preserves the finer-weight result on48 frozen operators and complete128px
decoders in both orientations. Ordinary array work remains892,928 vectors,
while modeled fixed returns fall to696,192(-22.03%). The prior K-packed path
uses794,496 array/return vectors with duplicated valid products. These are
distinct tradeoffs. Six semantic planes plus O(N) row scratch are checked;
finite-port overlap, total energy and real hardware timing remain unproven.
Output-interface energy share bounds the maximum whole-energy benefit.

[Compatible isolated-weight execution](../../reports/2026-12-08-isolated-weight-execution.md)
improves frozen-operator SSE on all48 operators in both orientations. Complete
128px PSNR rises49.87390->50.30473dB for row and49.28249->49.87780 for column,
with unchanged packed issue counts. Each new packed/unpacked pair preserves
final words, all24 layer trajectories and641 current source-grid records.
Row maximum raw error worsens despite improved MSE. Additional scale metadata
and the existing packing/MAC/port costs remain; this is a stronger standard
control, not an established energy gain or a new weight quantizer.

[Packed inverse-role products](../../reports/2026-12-08-packed-inverse.md)
preserve every same-grid output word and current controller decision on48
frozen operators and complete128px forwards covering24 dense3x3 layers.
Fixed-index isolation reduces modeled array returns11.02%, while valid MAC
slots increase7.07%. Current largest-range isolation can increase operand/return
traffic through weight-context diversity. These are conditional dispatch/event
results, not accelerator energy or speed. The C128 high-spatial layers account
for about40.3% of dense F2 issue geometry despite about25% of dense3x3 MACs;
uniform per-layer samples and the earlier twelve-layer scope miss this weighting.
No additional model, capture or output-array archive is introduced.

[Prepared-weight grouping control](../../reports/2026-12-08-isolated-weight-grid.md)
reduces transformed-weight SSE16.25%/15.51% for row/column by isolating coordinate1
with an additional scale group. All24 unique weight tensors are retained in the
statistics. This is a standard finer-granularity control, not a new quantizer;
the baseline receiver rejects unequal weight scales and no output-quality gain
is inferred from weight SSE alone.

[Executed isolated-coordinate inverse schedules](../../reports/2026-12-08-isolated-axis-inverse.md)
cover both axes on48 frozen operators and complete128px decoder forwards.
The seven-plane R4 hybrid improves native-crop fidelity versus the earlier R4
guard while reducing a unit-price scale/add/copy/sign action proxy by2.57%/1.13%
for row/column. It adds16.67% main-plane state. Observer, encoding, ports and
traffic costs are additional; array vectors/fixed FP32 returns do not shrink.
Dynamic isolated-index selection remains inconsistent across the two axes.
All weak controls, complete current headers and conditional frontiers are kept.

[Current inverse-axis scale sharing in complete cropped forwards](../../reports/2026-12-08-axis-decoder.md)
modifies twelve ordinary convolutions at128px on one existing latent crop.
They cover50.4724% of dense3x3-convolution MACs, not total model energy. Native
repeats match the historical reference exactly. All four fixed sharing-group
controls, both axes, per-layer statistics and43/48 exact routing flips are
preserved. Freezing Boolean routing alone does not remove final arithmetic
discrepancy. No output arrays or new model downloads are added.

[Isolated-coordinate source grids](../../reports/2026-12-08-three-plus-one-sources.md)
recover much of the source reconstruction quality of independent scales on48
frozen operators. Dynamically choosing the isolated index improves source SSE
only0.24–0.35% over the best observed fixed index. This remains a source-only
screen; inverse execution, whole-network quality and hardware costs are open.

Actual [decoder-only loading and full-resolution native replay](../../reports/2026-12-08-sana-decoded-quality.md)
confirm the 159,223,171-parameter/318,446,342-byte BF16 footprint below. Encoder
parameters remain meta and the denoiser is released before decoding. This
follow-up changes upstream projections while keeping the decoder native; it
does not evaluate a new decoder quantizer or hardware energy.

Neural image-decoder component of the pinned SANA-Sprint pipeline. Its spatial
convolutions and residual upsampling pathways are distinct from latent denoising.
The autoencoder's image-encoding path is excluded from this text-to-image scope.

- Checkpoint: `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers`, revision
  `aa76e7f4f4928f378716b6716a2130fba3caf5b1`, `vae/config.json`.
- Batch1 input:32×32 spatial latent with32 channels; output:1024×1024 RGB image.
- Decoder parameters:159,223,171; hypothetical BF16 payload318,446,342 bytes.
  Parameter payload is not compulsory per-request memory traffic.
- Matrix/convolution MACs:4,184,305,827,840 per decode.
- Spatial-convolution MACs:3,682,134,392,832, about88% of decoder MACs.
- Evidence: BF16 meta shape execution with a separate Torch dispatch FLOP check,
  not numerical model quality or hardware energy.

[Complete immutable component/request profile](../sana-sprint-06b/pipeline-geometry-2026-11-23.json)
retains every recorded convolution/projection shape and interface comparison.
[Request conditions and component balance](../sana-sprint-06b/README.md) explain
prompt encoding and denoising steps. Preserved preliminary and clean profiles
are in the [full statistical archive](../../reports/statistics/2026-11-23-adaptive/README.md).

[Exact-input decoder feedback results](../../reports/2026-11-23-decoder-feedback.md)
cover eight1024px outputs, BF16/INT8 weights, INT4/INT8 activations and a causal
row-statistic controller ablation. Full JSON statistics are archived; pixel
fidelity and MAC coverage do not establish generation quality or energy.

[Resize folding and source-placement results](../../reports/2026-11-23-resize-folding.md)
validate the known nearest-neighbor transformation, coefficient precision and
conversion before duplication, with complete per-branch statistics. Dense MAC
reductions and pixel fidelity remain distinct from hardware energy/task quality.

[Controller-path diagnostics](../../reports/2026-11-24-contract-validation.md)
compare fixed/recomputed quantizer scales on24 predeclared patches of one layer
across eight original/folded decoder trajectories. These local interventions
are not full-policy accuracy or whole-layer failure-rate measurements.

[Full controller replay and stability filtering](../../reports/2026-11-24-controller-replay.md)
cover19 controlled receivers (66.52% of original decoder dense MACs),112 cases
per INT4/INT8 precision and all decision/sensor traces. Original-backend replay
is bit-exact. Close fixed/live feedback comparisons remain unresolved on these
eight curated inputs. Conditional guard selectivity does not establish saved
reference work, energy or target-hardware correctness.

[Convolution uncertainty footprint](../../reports/2026-11-24-controller-guard-footprint.md)
retains both chosen dense lowerings and all row-cohort alternatives for the
predeclared local patches. High group certification does not imply proportional
reference-matrix savings; actual target im2col mapping is not asserted.

[Joint precision/transform and complete Winograd study](../../reports/2026-11-24-winograd.md)
compares native rounding, one-axis lowering, FP8 controls, producer support and
mixed BF16/F2/F4 execution on five reused decoder conditions. The shape-only
mixed controls improve all four follow-up pixel-MSE comparisons and issue17.66%
fewer input vectors than their uniform eight-bit F2 controls. This is not a
hardware-energy or population-level generation-quality result. All full output
arrays, coefficient/format metadata and unfavorable cases are archived.


## Decode-path profile,2026-11-30

Checkpoint: `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` at `aa76e7f4f4928f378716b6716a2130fba3caf5b1`.
Meta input: `[1, 32, 32, 32]`; output: `[1, 3, 1024, 1024]`.
The complete executed decode path contains4,184,305,827,840 dense matrix/convolution
MACs and70 convolution events. Spatial3x3 shape
candidates account for87.8550%; full3x3x3
candidates account for0.0000%.

These percentages are decoder-only mathematical work, not whole-generator
energy or speed. Independent Torch dispatch FLOPs agree with the inventory.
No weights or activation values were executed. Repeated causal chunks remain
separate; shape candidacy alone does not prove transform legality/efficiency
across cache boundaries or acceptable quantization error.

[Complete immutable profile](../../reports/statistics/2026-11-30-decoder-geometry/sana-decoder-meta-20261130-clean.json.gz),
[archive and hashes](../../reports/statistics/2026-11-30-decoder-geometry/README.md),
[reproduction](../../docs/generative-decoder-profiles.md).

## Matched INT8 scale controls,2026-12-01

[Four-input full-decoder controls](../../reports/2026-12-01-winograd-scale-formats.md)
keep K256/N128 INT8 products while changing scale representation. F2 linear
and three-fraction-bit dyadic scales give45.8708 and45.6522dB image PSNR;
F4 strict POT/dyadic/linear scales give32.7001/35.0977/35.6295dB. Finer
scales improve F4 but do not recover F2 quality in these conditions.
Source-storage quantization is disabled, transforms remain FP32, and all
inputs are reused development captures. Logical metadata and product counts
are explicit conditional formats, not measured physical traffic or energy.
[Preserved statistics](../../reports/statistics/2026-12-01-winograd-scale-formats)
retain complete outputs and the interrupted F4 process separately.


## Guarded spatial-axis pilot,2026-12-01

[Complete one-input1024 replay](../../reports/2026-12-01-sana-axis-pilot.md)
changes25 dense3x3 layers, including final RGB. Fixed A8/W7 five-product
execution preserves matched direct full outputs byte for byte while issuing
104,036,780 versus122,925,042 vectors. Hybrid source minima7/6 reduce work
further and lower pixel fidelity. The old two-dimensional F2 studies have a
24-layer scope and remain strong baselines; matched-scope controls are
required before ranking. No task-quality or hardware-energy win is claimed.


## Matched 24-layer axis control, 2026-12-01

[Complete retained evidence](../../reports/statistics/2026-12-01-sana-axis-matched24) confirms exact selected/direct outputs but an unfavorable comparison with the existing two-dimensional F2 linear-scale control on the same first native 1024 input: 46.46 versus 52.69 dB and 98.80 versus 62.42 million vectors. This weak result is retained; scale formats and source groups are confounded, and no energy or task-quality advantage follows.

[Explicit native-GEMM replay](../../reports/statistics/2026-12-01-sana-own-engine-complete) preserves six complete original/five/hybrid arrays and all changed-call counters against the matched Torch control. Backend equality does not improve the earlier unfavorable comparison with the two-dimensional F2 baseline.

[Exact factor-normalization pilot](../../reports/statistics/2026-12-01-sana-exact-factor) preserves every complete matched A8 output but reduces fixed-five issues by only 0.1844% on the first input. This weak result is retained; controller and weight-storage overhead can exceed the marginal benefit.

[Prepared-weight scale control linear63](../../reports/statistics/2026-12-01-sana-common-weight-linear63) preserves matched A8 direct outputs and gives 48.5074 dB / 98,705,642 vectors on the same first native1024 input. Known scale-format controls improve some tradeoffs but do not beat the existing two-dimensional F2 baseline in these two measured metrics.

[Prepared-weight scale control linear42](../../reports/statistics/2026-12-01-sana-common-weight-linear42) preserves matched A8 direct outputs and gives 46.4057 dB / 95,383,999 vectors on the same first native1024 input. Known scale-format controls improve some tradeoffs but do not beat the existing two-dimensional F2 baseline in these two measured metrics.

[Prepared-weight scale control dyadic363](../../reports/statistics/2026-12-01-sana-common-weight-dyadic363) preserves matched A8 direct outputs and gives 48.3680 dB / 98,818,832 vectors on the same first native1024 input. Known scale-format controls improve some tradeoffs but do not beat the existing two-dimensional F2 baseline in these two measured metrics.

## Current-region filter routing and observer cost, 2026-12-02

Two reused native-input sets of four complete 1024px decodes compare fixed F2,
fixed SFC46 and live rank-one signed-POT integer observation. Seven narrow
convolutions retain BF16-F4; 17 wide convolutions select F2/SFC46 per common
4 × 4 output region. Both current source encodings and observers execute, and
only selected receiving products run. The observer uses weight-only setup and
current quantizer residuals, without activation calibration.

| Input set | Fixed F2 pixel PSNR | Shift-observer pixel PSNR | Issued windows versus fixed F2 |
| --- | ---: | ---: | ---: |
| Discovery, four inputs | 46.14424 dB | 46.09469 dB | −7.59515% |
| Followup, four inputs | 43.22907 dB | 43.33567 dB | −7.58295% |

[Discovery evidence](../../reports/statistics/2026-12-02-sana-discovery-shift-observer-full-decoder)
and [followup evidence](../../reports/statistics/2026-12-02-sana-followup-shift-observer-full-decoder)
preserve all raw/image arrays, masks, estimates and work ledgers. Each passes a
fresh-restored independent audit of four aggregate/16 per-input containers,
288 layer calls and 204 decision files. Fixed controls retain their previous
common-region output bytes. Fixed SFC46 remains the lower product-count
comparator: 147,890,176 versus 184,492,032 issued windows over each four-input
set, at 45.99134/43.19933 dB respectively. It is not displaced by the adaptive
path on both measured axes.

The shift observer removes five coefficient products per padded coordinate,
but retains five shifts with corresponding sign/zero controls, two component squares, floating
group postscaling and source residual formation. This full-network campaign
uses the dense observer. In separate frozen-block
[discovery](../../reports/statistics/2026-12-02-sana-discovery-integer-observer-gating)
and [followup](../../reports/statistics/2026-12-02-sana-followup-integer-observer-gating)
probes, actual zero-group compaction reduces observer component squares by
18.68035% for the 17 wide operators while preserving all dense states/energies
byte for byte. Flag, index, gather/scatter and diagnostic-buffer costs remain
explicit. That local result is not combined into the full-network counts above.

These are pixel fidelity and software-issued window counts, not task accuracy,
generation quality, physical traffic, target speed or energy. The surrogate
has no strict local-error guarantee, and M64 materializations do not prove a
finite target-buffer schedule. See [the reproduction guide](../../docs/reproduce-paired-observers.md).

## Shared discrete weight banks, 2026-12-02

[Discovery](../../reports/statistics/2026-12-02-sana-discovery-shared-weight-bank)
and [followup](../../reports/statistics/2026-12-02-sana-followup-shared-weight-bank)
each execute five complete paths on four reused inputs. Verified shared INT8
planes and row-fused products preserve the original auto path's raw/image
bytes, all 68 wide-call policy records and issued window counts. Logical
scales remain separate; proportional real coefficients are not assumed equal.
Code mismatches have independent fallback planes.

The 17 wide-layer contexts retain 182,386,688 code bytes instead of 245,825,536,
a 25.80645% reduction. These are sums across prepared contexts, not simultaneous
on-chip residency. The largest layer's code bank is 46 MiB versus 62 MiB for
the two independent contexts; scales, descriptors and working tensors add memory.

| Four-input set | Independent cold RHS requests | Shared cold RHS requests | Reduction |
| --- | ---: | ---: | ---: |
| Discovery | 1,749,280 | 1,312,636 | 24.96136% |
| Followup | 1,761,880 | 1,320,676 | 25.04166% |

Requests assume cold residency for each M64 epoch and use source/RHS zero
flags on both sides. Retention and legal alternate schedules can change them.
The Torch reader still gathers 51.12/51.38 billion RHS INT8 values and creates
additional source concatenations; the ledgers retain these costs. Capacity and
request reductions do not establish physical traffic, target speed or energy.

Fresh-restored independent audits check five aggregate/20 per-input containers,
384 layer calls and 272 decision containers per set, including plane maps and
hashes, saved-estimate policy rules and cold request unions. Full live source
flags, observer estimates and products are not regenerated by that auditor.
The separate spatial-inverse implementation changes FP32 summation and is not
part of these byte-identical controls or their memory claims.

## Shared adjacent-tile basis screen, 5 December 2026

The [source/output opportunity screen](../../reports/2026-12-05-winograd-tile-basis.md)
uses two existing native inputs, 24 convolutions and 16 adjacent4×4 output
regions per operator/input. Four adjacent F2 tiles share one Haar detail mask
across Winograd coordinates and channels. This is an unquantized linear screen,
not an executed INT8 decoder or a cheap deployed selector.

Even an output-informed oracle at squared per-region error budget2^-12 omits
only89/73 of110912 potential K256/N128 vectors with all output panels counted.
Nominal inverse additions increase from105984 to141168/141192, plus17,891,328
input-Haar scalar additions per input. The first source-only screen's larger
unweighted percentages are not complete operator-cost reductions. Saved FP64
outputs permit diagnostic omission-error measurement without new receiver GEMMs;
uniform bias cancels in detail rows. Strict-budget benefit is weak before
controller, precision, memory and physical costs. Larger bases/different policies
remain untested. All96 numerical containers, four reports/logs and independent
192/576-case matrix audits are retained. No target energy or task-quality gain.

## Prefix refinement and physical read granularity, 5 December 2026

The [source-cache study](../../reports/2026-12-05-winograd-prefix-refinement.md)
preserves1728 explicit FP32-F2/POT8 queries across three bounds, two observer
contracts, two backing layouts and scalar/32B/64B accesses. Independent replay
rebuilds the prefix bytes and fetched-source views without producer helpers.
Raw BF16 backing remains resident; this is a local-cache alternative.

Signed tail bounds need only393743/392680 scalar values on the two reused
inputs, but64B NHWC refinement reads4839552/4748288 bytes, approximately half
the unique sampled raw source payload. Ideal backing/local break-even is only
0.8631/0.8797 before extra logic. E7 preservation is substantially stricter.
The header/q8 followup case has a tiny1.0017 ideal ratio margin, not a universal
negative result. A free offline layer-admission oracle keeps12/24 layers;
its hindsight is not a deployed policy or model calibration.

All48 saved source tensors match numerically;30 match bytes and18 differ in
zero signs. This does not establish raw simulator bit identity or preservation
of the older linear-scale controller. Full lossless11 storage expands on the
aggregate sampled SiLU-heavy sources, unlike the earlier LTX experience.
All48 numeric containers, three reports/logs and the initial failed layout
preflight are retained. Strong raw/lossless cache formats, physical packing,
causal format choice and actual tier/logic energy remain required comparisons.

## Fixed-choice streamed-inverse control

The [seven-path diagnostic](../../reports/statistics/2026-12-02-sana-frozen-routing-smoke)
keeps reference routing choices while recomputing current source quantization,
both observers and selected receiving products. On one reused native input,
image PSNR versus native nearly returns to the materialized value, while raw
output RMS relative to materialized computation remains 0.00305453 (about0.758
of its error RMS versus native). Thus fixed routing does not restore the output
itself. The full independent audit checks7 aggregate/7 per-input arrays,
144 calls and102 decision containers; all six unchanged paths retain previous
raw/image and complete decision-array bytes. This is an offline conditional
intervention, not an online hardware policy or additive causal decomposition.

The [official checkpoint card](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers)
describes one-to-four-step inference and uses two steps in its example. The
existing two-step captures are therefore a supported few-step setting, not an
inherently under-converged conventional twenty-step run. Broader prompt/seed
coverage and task-quality checks remain necessary; increasing the step count
outside this distilled model's supported regime is not a substitute.

## Value of choices on frozen blocks

The [discovery](../../reports/statistics/2026-12-02-sana-discovery-routing-value-controls)
and [followup](../../reports/statistics/2026-12-02-sana-followup-routing-value-controls)
controls retain all70settings and4096conditional random draws per setting.
At the pre-existing rank1/margin1 point, current `ipot8-r12` choices have about
2.21%/2.54% lower pooled local SSE than the within-operator same-count random
expectation. Every operator preserves its candidate count, matching nominal
dense work. These frozen CPU-aggregation results do not match sparse executed
work, include controller overhead or establish modified full-network quality or
energy savings. True-error best assignments remain offline bounds.

Freshly restored campaigns/dependencies pass independent NumPy checks of70
policies,286720draws,1680operator-policystrata and96integeraggregations each.
The [reproduction guide](../../docs/reproduce-routing-value.md) explains parent
audit bindings, saved masks/estimates and conditional interpretation. These
inputs and settings are reused, so this is not a pristine holdout comparison.


## Transform-axis and output-work geometry, 2026-12-04

The pinned shape inventory atK256 gives the same row-primary partial-vector total after adding one-axis F2 alternatives, while external accumulation/inverse additions fall15.522% and input-transform additions11.740% relative to the best direct/spatial/full3D F2 alternative. These conditional component counts do not override the earlier unfavorable full-decoder one-axis quality control.

[Complete comparison and assumptions](../../reports/2026-12-04-winograd-reduction-and-output-cost.md),
[all per-operator statistics](../../reports/statistics/2026-12-04-winograd-reduction-axis-costs/README.md).

## Cross-coordinate range-sharing control, 2026-12-04

On the retained F2/F4 native-source samples, sharing all coordinate ranges at
INT8/K256 adds only0.0050/0.0979 percentage points of potential zero vectors,
while transformed-source RMS grows about3.56×/4.84×. Sharing four coordinates
adds no zero vectors and still increases source error. This simple grouping
is a weak gating candidate; source RMS is not receiving or final image error.
[All900 records and cost limits](../../reports/2026-12-04-crossplane-scale-sharing.md)
remain available without retaining another copy of the input arrays.

## Exact integer-transform headroom and output panels, 2026-12-05

The retained two-input/48-operator screen shows a weight-panel bottleneck:
after affine recentering,7175 of17280 W7 group/output columns individually
fit INT8 transformed weights, but no originalN128 panel fits completely.
Input representability alone therefore overstates available fast paths.
Free per-group output-column regrouping offers only0.287%/0.350% saved vectors
for A8/W8, before scatter, state, transforms and programming. This variant
is weak at that precision even under favorable packing assumptions.

At A8/W6 the actual original-panel selector saves7.675%/8.881% sampled
vectors against zero-aware direct convolution that packs all nine live taps
beforeK256 padding. Lower source/weight widths offer larger conditional
counts but need their own full-decoder quality tests. The offsets preserve
the declared integer source/weight code result; they do not establish native
FP32 bit identity or hardware energy savings. Existing post-transform F2/SFC
controls have different source/weight quantizers and remain strong baselines.

[All4104 cases, independent replay and correction/bank costs](../../reports/2026-12-05-spatial-affine-winograd.md)
are preserved with48 NPZ files and both logs. These are exploratory reused
regions, not an independent generative-quality dataset or a new filtering identity.

## Exact overflow terms and cohort granularity, 2026-12-05

The [next matched screen](../../reports/2026-12-05-spatial-winograd-digits.md)
executes wide F2 values as exact low/high INT8 terms instead of rejecting an
entire operand. Factoring known endpoint scales and using no offsets saves
32.438%/31.464% sampled vectors against the same A8/W8 regional-code direct
convolution. All extra digit products are charged. Independent replay confirms
912 cases and1488 selected integer-output column witnesses. This establishes
an integer-code computation contract, not FP32 identity or image quality.

The simpler four-adjacent-tile cohort already saves29.716%/27.843%; fine-row
compaction adds only2.72/3.62 percentage points of direct work. Larger recorded
cohorts reduce the count advantage, but may amortize programming differently;
their selected regions are not necessarily physically adjacent. All5472 cohort
controls, weak modes and raw masks are preserved, with no target-cycle claim.

Only about0.12% of source values have nonzero high digits, yet prepared weight
digit banks total119472128 aggregate bytes versus36864000 for direct weights.
That is not a simultaneous-residency or compulsory-transfer measurement.
Source sparsity alone therefore cannot select a schedule. Complete operator
fidelity, post-transform F2 controls, finite bank reuse and input/output costs
remain the next gates before treating this as a hardware-energy result.

### Complete-output gate for the initial POT/POT encoding

[Actual execution and independent full-array replay](../../reports/2026-12-05-spatial-digit-quality.md)
now check all captured channels/positions:26542080 integer values over three
source-offset implementations, with8847360 canonical group values and both
FP32 retirement graphs independently regenerated. All48 native POT cases have
byte-identical group/physical-partial results; a constructed valid INT8
convolution shows why this is not a universal floating-point identity.

The regional candidate beats post-transform F2/POT in31 of48 operators but
F2/linear in zero. Pooled relativeL2 is0.019875/0.019544 versus0.018390/0.017366
for F2/linear. That stronger control also needs138240 dense vectors per input,
below192402/195175 for the no-offset digit path. Current POT/POT is therefore
a verified reference, rather than a selected energy optimization. The next
matched control separates source and weight linear/POT scales, measures its
actual extra digit products and then revisits finite memory/programming costs.

### Current source/weight scale ablations

The [three changed-scale controls](../../reports/2026-12-05-spatial-linear-controls.md)
now have complete execution and independent arithmetic/work replay. Linear
scales on both operands reduce pooled frozen-operator relative L2 to
0.014056/0.014027, compared with 0.019875/0.019544 for POT/POT. Issued vectors
increase to 203591/207966; saved work against matched direct convolution falls
to 28.509%/26.973%. The new point beats post-F2 linear8 on 28 of 48 individual
operators, but uses about 47–50% more matrix vectors than its dense control.
It is a quality/work tradeoff requiring higher-precision post-F2 comparisons.

All three changed encodings have small nonzero FP32 retirement differences;
exact integer reconstruction does not imply floating bit identity. Prepared
linear weight-digit banks also grow to 120913920 aggregate bytes. All 144 new
array containers, reports, per-operator statistics and logs are preserved,
including weak cases. These repeated frozen inputs are not a holdout or final
image-quality measurement, and neither vector counts nor CPU runtimes measure
target energy.

### Stronger post-transform precision and zero-aware work

The [next complete control](../../reports/2026-12-05-winograd-precision-controls.md)
executes all INT8 digit terms for post-F2 A8W8, A9W8, A10W8, A8W9 and A9W9.
Independent replay checks 176947200 integer values, 22609920 FP32 outputs and
240 quality records. The actual zero-aware A8W8 count is 110912 per input,
below the previous 138240 dense shape denominator; retain the stronger count.

A10W8 reduces pooled relative L2 to 0.012748/0.012110 and beats regional
linear8 on all 48 operators. It needs 221824 vectors per input, compared with
203591/207966 for the regional method, but only 70778880 aggregate prepared
weight-bank bytes versus 120913920. Source precision 9 and 10 have equal
measured part occupancy here, with A10W8 more accurate on every operator.
The regional path therefore retains a modest matrix-work advantage requiring
full source/vector/memory costs; it is not selected by its direct-only savings.

The new A8W8 implementation exactly matches a fresh established Torch CPU
control. Historical GPU outputs differ slightly, and those differences are
preserved separately. Both an initial cross-platform identity failure and a
pooled-sum rounding failure remain archived alongside the successful independent
audit. These are frozen reused samples; complete-network quality and hardware
energy remain separate evaluations.

### Sparse high-weight corrections and vector obligations

The [exact substitution study](../../reports/2026-12-05-sparse-high-winograd.md)
executes six prepared-degree routes on the original regional linear8 fast/direct
subset. All 53084160 integer mode values match the parent outputs. Independent
direct convolution checks 8847360 canonical values, and packet/work replay
checks all 4320 programs and binds every reported mode output identity.

Routing every high-weight bank through ELL corrections removes 33.34%/33.91%
of matrix vectors, but introduces 2.284/2.310 million padded vector steps and
3.178/3.215 million optimistic fixed-slot read rounds at 128 banks with perfect
address multicast. Maximum prepared column degree is 194. The unrestricted
route reduces aggregate array-plus-packet payload from 120913920 to 86153960
bytes, but cannot be selected from sparse density or matrix counts alone.

Degree-1 routing removes only 0.32–0.34% of matrix work; degree-8 about 3.01–3.17%.
Charge both the new correction and the old array path's removed reconstruction,
then account for gathers, setup, source decode and inverse/VPU contention.
Bank-obligation counts are not measured physical loads or cache misses. The
retained weak routes and actual packed programs help separate storage compression
from sparse execution; these reused local inputs establish neither target energy
nor full-network quality.

### Matched compressed storage and materialization

The [actual packet comparison](../../reports/2026-12-05-winograd-packet-storage.md)
applies identical dense/CSR/CSC/bitmap choices to regional and post-transform
weight digits. Regional high banks compress to 5710272 bytes, including packet
framing. Their fair zero-aware live-dense control is 47769088 bytes. With low
digits and shared scales, regional prepared weights total 71346752 bytes;
post-W8 totals 66688512 and is shared by A8W8/A10W8. These are aggregate
prepared representations, not simultaneous buffer occupancy or required loads.

Current linear regional source high digits occupy only 0.235/0.250% of values.
Including scales, one source traversal uses 8129088/8145408 bytes versus
9791104/9785536 for post10. Combining prepared weights with that traversal,
regional storage is still about 3.92/3.95% larger than A10W8, although nine
operators per input favor regional storage. Independent 64-byte packet alignment
reduces its source advantage further. The 5824 all-zero rows per input coincide
with native FP32 transform zeros in these captures.

Independent replay regenerates 655360000 bank values and 71565312 source values,
every complete stream hash and representative saved packets. Only small packet
witnesses are stored again; original operands and checkpoints are reused.
Full-bank expansion and live-masked writes are distinct conditional interfaces;
compressed-resident inline decoding is another established hardware option.
Lossless storage does not establish a row-delivery schedule, energy gain or a
new complete-network quality result.

### Wider regional source precision

The [four-width numerical screen](../../reports/2026-12-05-regional-wide-source.md)
keeps prepared W8 fixed and raises current-region source precision to 9/10/11
bits. Pooled relative L2 falls from about0.0140 to0.0111–0.0119, but source
high-digit density grows from about0.24% to12.8–13.9%. Forced-F2 presence counts
grow from220986/224579 to358946/360658; these counts do not execute the array or
include the original direct fallback. A9 improves pooled error against post-A10W8
but beats it on only14of48 individual operators. Stronger post precision and
complete storage/lifetime costs remain necessary controls.

All eight-bit integer groups and retired outputs match the original execution.
Independent replay regenerates35.39million integer and18.09million FP32 values,
all192quality records and presence metadata. Only per-region errors and hashes
are stored again. These reused local operators establish neither a wider
hardware executor nor full-network quality or energy gains.

### Strong one-sided post-transform control

The [executed high-precision comparison](../../reports/2026-12-05-one-sided-post-precision.md)
uses balanced radix256 and full signed INT8 dots. Its explicit symmetric32639
code limit is not the complete INT16 range. Source8191/W127 and source32639/W127
both execute221824 vectors per input and retain70778880 prepared bank bytes.
Pooled error changes only from0.012299/0.011662 to0.012295/0.011662; the second
input and four individual operators become slightly worse on the nonnested
grid. Raising weight precision instead doubles prepared banks and retains one
source digit, requiring a different memory/retention comparison.

Independent replay checks106.17million integer values,13.57million FP32 values,
all144metrics and all work/code/scale identities. These are stronger frozen
operator baselines; an adaptive policy still needs complete source/weight/result
lifetimes and whole-network quality, rather than a favorable pooled bit-width
comparison. No target energy result follows from equal product counts.


## Producer-created codes and exact transform controls — 5 December

On the same two frozen inputs and48 sampled operators, pixel128 POT8 source
codes pass through an integer F2 transform without further source quantization
when scale spread fits six-bit headroom (all tested cases did). Exact trimming
and an equally capable floating-transform/dyadic-packing baseline have identical
code/work/output identities. Pooled relative L2 is0.017036/0.016482, with
172771/177542 actual modeled matrix vectors. Same-producer linear8 has error
0.021639/0.020621 at110912 vectors; original-source stronger post controls remain
more accurate. This is a local representation tradeoff, not full-model quality
or an integer-only energy gain. [Complete comparison and evidence](../../reports/2026-12-05-producer-exact-winograd.md)
retain every control and independent212M-integer replay. Finite lifetimes and
actual service costs remain open.


## Current-block clipping objective screen — 5 December

For the same48 frozen operators, current unweighted source SSE selects a smaller
POT step in a minority of cells and improves pooled local relative L2 from
0.017036/0.016482 to0.016689/0.016323. Actual modeled vectors rise from
172771/177542 to174125/179139. Prepared weight-diagonal scores offer inconsistent
extra benefit and add scalar operations/metadata. Fixed half/quarter clipping is
strongly worse. [All controls, choices and independent checks](../../reports/2026-12-05-producer-clip-scores.md)
are retained; no full-network or energy advantage is established. Source-only
SSE is a useful comparator; this weighted variant is not supported as a leading
optimization by the current gate.


## Producer stripes and stronger local-memory controls —5 December

The [current producer-stripe replay](../../reports/2026-12-05-producer-stripe-receiver.md)
retains all48 frozen operators and270 matched integer/FP32 frontend records.
All old coordinate products and encoded reference outputs match; known early
inverse controls change local outputs by less than9e-7 of the existing
quantization-error norm on the two captures. This is neither bit identity nor
new full-network quality evidence. A hypothetical C/O1024 cohort admits an
FP32 stripe frontend under2MiB argument/result budgets, charging8×source rereads
and1.5×inverse/accumulation additions. Original-order stripes also fit but read
more. Shared encoded source, stronger raw/post-transform controls and physical
bank/codec/weight/result costs must be compared before attributing savings to
integer arithmetic or source compression alone.

## Compatible integer filter preparation —6 December

A [weight-only screen](../../reports/2026-12-06-compatible-winograd-weights.md)
uses24576 deterministic filters from24 existing BF16 decoder layers, with scales
covering complete O/K256 groups. Known controlled rounding preserves the F2
filter-image constraints and an exact shared spatial3×3 operator. Sample-pooled
impulse-operator relativeL2 is0.019407, versus0.013970 for spatial INT8 and
0.015161 for independently coordinate-scaled transformed INT8. The compatible
coarse spatial-limit14 control is much worse,0.124309. Both useful and weak
controls, exact rational floor/minimum checks and the pooled-audit correction
are retained. These static coefficient metrics cannot be compared directly to
captured-activation or whole-decoder errors. Exact compatibility is an enabling
control; practical live selection, wide-code digit work and task/energy benefits
remain unestablished. Universal spatial/Winograd models and integer transforms
are existing literature, not novelty claims.

## Exact matched-mode replay —6 December

Correction: the first replay counts each direct/one-axis tap separately. Short
C groups can pack multiple taps into K256 without changing their common scale.
Its no-diversity finding is conditional on that weaker unpacked schedule; it
cannot reject the packed alternative. A matched strong-control replay is pending.

The [complete compatible-mode gate](../../reports/2026-12-06-compatible-integer-modes.md)
checks all48 old operators and270 K/N groups. Direct, one-axis and F2 match an
independent direct integer oracle on8.847M unique group values and are bit-identical
on4.522M local FP32 outputs. Yet F2 wins every current vector-count comparison;
a hindsight selector saves nothing. Common-operator local L2 is0.021102/0.020209,
with untrimmed F2 vectors184044/189394. These points are weaker than prior
post-A8/W8 on error/vector metrics; observer/traffic/weight costs differ, so no
total-energy dominance follows. Treat exact compatibility as a reusable control,
not a supported adaptive optimization. Coordinate trailing-zero trimming and
physical costs remain strong-control requirements. Real prefixes fit INT32,
but a valid synthetic case overflows it; wider support or a safe cheap bound
cannot be omitted.

## Strong packed mode baseline —6 December

The [matched K256 packing correction](../../reports/2026-12-06-compatible-mode-packing.md)
retains all sources, codes, group integers and final FP32 outputs bitwise. Packed
winners are direct14 groups, one-axis2 and F2254. Hindsight per-group selection
uses181671/186877 vectors versus F2184044/189394, about1.3% less. A post-hoc fixed
mode per layer already reaches181724/186946: almost all benefit comes from direct
conv_in(C32). Additional per-group headroom is below0.04% of F2 vectors on these
two sources. This supersedes any general no-diversity inference from unpacked
taps, but still does not justify a complex live policy. Quality is unchanged;
trailing-zero normalization, physical banks, mixed weight setup and full-model
quality remain missing strong-control/cost checks.

## Exact fixed-scale weight distortion bound —6 December

The [spatial lattice gate](../../reports/2026-12-06-spatial-lattice-weights.md)
reuses the same24576 filters/steps. Known coset decoding reduces compatible
impulse-operator L2 from0.01940732 to0.01929257; the exact unbounded fixed-scale
lower bound is0.01929256. Independent rational arithmetic certifies24575 kernels
attain that lower bound while satisfying the INT8 transformed box. Thus this
sample offers negligible further coefficient-search headroom at those scales.
Different scales/formats and activation-sensitive quality remain open; the static
coefficient result does not improve or predict final neural-network quality.

## Raw activation storage control —6 December

The [source-only preflight](../../reports/2026-12-06-frozen-source-storage.md)
checks all48 old arrays without loading weights. All10063872 saved values and
79488 producer128 cells are BF16 bit-exact. Thus a two-byte raw-source control
preserves these sampled inputs; a four-byte-only storage comparison is weaker.
The patch totals include overlap and do not estimate unique source traffic.
FP32 transform/result workspaces, headers and finite-memory schedules still
need separate accounting. No additional inference quality result is claimed.

## Joint raw-source scheduling controls —6 December

The [joint raw schedule study](../../reports/2026-12-06-joint-raw-schedules.md)
retains1,152 conditional inventories and5,367 independently audited frontier
points for the8 unique geometries among24 old layers. On1024px C256->128,
coordinate streaming can retain all16 weight contexts in arguments while still
programming the array6384 times. On512px C256->256, smaller cohorts eliminate
most backing reloads but increase context programming. Early high-channel
shapes trade source rereads against fewer context actions under panel-first
striping. Streaming's extra transformations/source reads remain charged.
These are stronger raw controls for source-format research, not measured energy,
physical bank throughput or new complete-network quality results.

## Bounded producer-coordinate preparation —6 December

The [producer stream replay](../../reports/2026-12-06-producer-coordinate-stream.md)
checks17.89M codes/exponents across48 old cases without weights or new products.
A K256 coordinate row uses1024B INT16 scratch and512B digit storage, with a
separate2*M common-exponent table and a charged zero-detection/header scan.
All350313 old digit vectors remain; streaming changes state lifetime, not sampled
matrix work or quality. Downstream masks/exponent FIFO, paired output state,
source layout and whole-graph residency still need joint cost accounting.

## Source capacity is not universally the active bottleneck —6 December

The [three-way representation inventory](../../reports/2026-12-06-representation-costs.md)
retains1,712 conditional profiles and6,804 independently checked new points.
On1024px C128/C256 with128 outputs, raw streaming already reaches399 cohorts
and keeps all16 weight contexts; local source recoding adds no capacity-derived
context/fetch benefit. Higher-channel cases instead trade source rereads against
weight retention. On512px C256->256, a properly chosen raw cohort already fetches
weights only32 times; source recoding reduces programming events rather than
eliminating those same reloads. Additional digit ports, quantizer implementation,
output-panel blocking and direct filling remain decisive controls. No energy or
new complete-model quality result is inferred from these counts.

## Headroom and sparse HIGH activations —6 December

The [source-headroom screen](../../reports/2026-12-06-adaptive-headroom.md)
retains all4,864 window/K256 decisions over the same48 captures. Reducing h6 to
h0 changes actual panel-weighted matrix vectors from172771/177542 to
118952/119043, but source errors are layer-dependent: input0's early
`up_blocks.4.0.conv` rises from0.0244 to0.0486. Pooled source errors hide this.
The compact two-byte certificate has only2.22%/3.08% eligible-work reduction at
4% tolerance, with361/300 original-BF16 fallback windows still unpriced.

At unchanged h6, one-nonzero HIGH activation rows account for13633/12097 matrix
vectors. Their actual HIGH magnitudes never exceed two in these samples. This
permits a hypothetical sign/shift/add vector correction using cached W8 rows,
unlike the earlier sparse HIGH-weight ELL path. All per-window degrees and
maxima are saved. That source-only screen did not execute correction; the replay
below closes the numerical gate. VPU/bank service and changed-network quality
remain unverified, and these counts do not measure energy.

## Executed sparse correction and layer counterexamples —6 December

The [operator replay](../../reports/2026-12-06-activation-high-correction.md)
executes all five sparse-degree routes at h0/h1/h2/h6 on the same48 operators.
All routes preserve each control's final output; every h6 output matches history.
Independent coarse-code/dot reconstruction verifies707.79M FP32 group values.

The h1 pooled output error changes only about0.2% relative to h6, but its worst
layer grows15.09%/14.84%. The h0 pooled error remains below the original-source
post8 control while improving only3/24 individual layers in each input. Pooled
error therefore does not select a reliable model policy. Per-layer ratios and
per-region errors are saved, including every weak case.

Exact h6/degree1 replaces13633/12097 matrix vectors with the same number of
padded vector corrections; its sampled coefficients remain within magnitude2.
VPU/bank service, post-transform wider-precision sparse controls and full-decoder
quality are still required. No energy or complete-network quality gain is shown.


## Opportunistic post-transform A9 and cache counterexamples —6 December

The [new frozen-operator replay](../../reports/2026-12-06-opportunistic-precision.md)
selects A9 only for current K256 rows whose radix256 HIGH has at most a global
number of nonzeros; other rows use A8. For threshold8, pooled relative output
error is0.014165/0.013876 versus fixed A8 0.018390/0.017366 and full A9
0.014059/0.013450. All48 individual operators improve over A8. Matrix vectors
remain110912 per input versus221824 for full A9, but258338/265343 additional
padded vector corrections and their weight reads are required. No offline
per-layer activation fitting is used; these two inputs are still a screened
sample rather than an unseen whole-network quality test.

All original-source precision controls, sparse packets, precision maps and
per-region errors are saved. Independent reconstruction checks107.35M coverage
codes,212.34M group results and27.13M final values. Wider A14/32639 HIGH parts
have no S<=8 rows; exact A8 nibble splitting also has negligible low-degree
coverage. Keep these negative observations alongside the useful A9 result.

A cold8KiB exact-result cache removes only5.29%/4.34% of correction steps in
one declared order/cohort configuration while adding about30MB local traffic.
An approximately equal-capacity weight-row cache instead removes76.71%/76.00%
of RHS bank reads but none of the vector work, and adds local accesses.
All5376 conditional cache cases are independently replayed and preserved.
Neither result establishes target energy, physical bank service or a general
full-image hit rate. Zero-gated arrays, coalesced outputs and sparse injection
remain necessary hardware controls before claiming an efficient implementation.


## Same-code array activity and correction service —6 December

The [conditional partial-forwarding replay](../../reports/2026-12-06-systolic-partial-activity.md)
retains1152 topology/order/schedule cases across4320 frozen plane/K/N128 contexts.
All76 integer group outputs match the previous independently audited A9/S8
identities. Same selected precision needs169544/170949 LOW+HIGH array vectors;
full A9's221824 is a different-quality comparator. HIGH contains only1.27%/1.30%
of the nonzero products, so dense active-MAC estimates are an unfair baseline.

In the declared128-stage adjacent-dual-K chain, front tails and window-major
sample order, removing HIGH reduces internal XOR counts by31.32%/31.91% against
batched parts. This is potential forwarding activity, not measured energy; an
output-stationary or transparent-stage array requires a different model.
Coalescing outputs eliminates the extra HIGH FP32 boundary transfer, while
batched coalescing requires up to32KiB of partial values plus row tags.

One128-component correction step per cycle has an optimistic258338/265343-slot
service floor, exceeding the ideal same-code array's169544/170949 input slots.
Parallel narrow correction and its weight ports remain possible design choices,
with no target-cycle conclusion. General FP32 VPU correction is not established
as efficient just because fewer array vectors are issued. Target dataflow and
fresh strong asymmetric activation quantization are explicit next comparisons.


## Strong affine8 baseline and scalar-error counterexamples —6 December

The [post-F2 affine replay](../../reports/2026-12-06-post-affine-controls.md)
uses the original48 sources, fixed W8 and inverse. Current zero-point8 improves
all24 operators per input: pooled error0.016259/0.015597 versus symmetric A8
0.018390/0.017366. Adaptive A9/S8 remains more accurate at0.014165/0.013876,
with more correction steps. All three historical controls replay exactly.

The free-FP32-offset control instead improves17/24 per input and has worst layer
ratios1.3050/1.2947 to symmetric A8. Smaller containing range alone does not
establish better operator fidelity. Against zero-point8 it has lower ideal source
SSE on23/48 operators but lower output error on18/48; eight cases have lower
source SSE and higher output error. This does not isolate a causal mechanism or
establish changed-network quality, but it is a useful scalar-error counterexample.

Prepared I16 weight sums require256B per padded N128 bank; a once-per-context
read is a stronger control than reading that sum again for every source row.
Offset arithmetic, resident state and metadata remain charged. New independent
replay verifies35.78M source values,70.78M dot values and9.04M final values;
headers, clipping, source errors and per-region errors are all preserved.
Zero-point8 is an established baseline, not a new algorithm. Range-aware
selection between it and sparse A9 is the next coupled variant to execute.

## Range-gain selection hides layer regressions — 6 December

The [coupled-controller experiment](../../reports/2026-12-06-range-carry-precision.md)
executes all sixteen global range-gain/carry-budget combinations on the same
48 operators. Coarse rows use current-range zero-point8; selected fine rows
use sparse A9. No future output or fitted layer parameter selects a mode.
All four historical controls replay exactly, and an independent direct-dot
audit verifies every new decision, arithmetic result and conditional ledger.

With degree limit 8, gain 1.5 removes 19.3%/20.6% of sparse correction steps
relative to the ungated coupled policy. Pooled error remains close to earlier
A9/S8 at 0.014230/0.013877, but the worst layer ratios to that policy are
1.12350/1.19684, and offset work grows. Gain 1.25 already has worst layer
regressions of 5.48%/7.27%; gain 1.75 loses most of the quality benefit over
zero-point8. A scalar resolution proxy and pooled error are insufficient
controls for this decoder sample. This does not reject all adaptive policies.

Source grids, carry degrees, selection masks, per-region errors and all weak
variants are retained without copying checkpoints or full outputs. The two
inputs remain development observations; neither target energy nor changed
complete-network quality has been measured. Sparse additions, coarse offsets,
failed fine-encoding trials and metadata traffic remain distinct obligations.

## Single-pass sparse extension and its stronger controls — 6 December

The [signless packet/product replay](../../reports/2026-12-06-sparse-sign-extension.md)
preserves the earlier A9/S8 integer and final outputs on all 48 operators.
Its restricted [-255, 255] codes need only overflow positions: correction
polarity follows LOW. An actually serialized header uses 5–13 bytes per row,
including the FP32 step. Every I8 product is repaired in its upper byte, and a
separate byte parser/native-wide dot audit verifies all cases.

Repeated padded data plus headers total 29.206/29.213 MB per input, about
5.25%/5.36% below an explicitly packed mixed-native8/9 control with scale/mode
headers. A native9 core consuming the same sparse packets has identical input
traffic; a gated extra partial-product row can also implement the same arithmetic.
Thus this is a stronger single-pass comparator, not evidence of a novel PE.

Isolated transactions on a shared 256-byte interface require a second transfer
for any nonempty header. Side-channel service or packing across rows, flag
fanout, correction area/timing and fixed-source quality remain separate issues.
No target energy, throughput gain or new quantization-quality result is claimed.

## Full-A9 source format and portability controls — 6 December

The [source-only image/video comparison](../../reports/2026-12-06-cross-model-extension-statistics.md)
actually serializes full-A9 index/bitmap headers on the same 48 post-F2 sources.
The global S8 rule refines 48.60%/50.01% of active source groups. Full A9 needs
621019/609039 header bytes versus 266533/268412 for S8, over the same 8945664
LOW bytes per input. It avoids projected failed coarse-encoding trials but
increases overflow entries from 71973/73852 to 469070/455842.

This is a source-format/encoder tradeoff, not a new output-quality experiment.
The historical integer identities match, and a separate parser/statistics
audit verifies the new packets. Dynamic zero-point8 and POT-E4M3 source controls
are retained. LTX projection roles have sharply different fine-selection
coverage, limiting transfer of a favorable decoder result to other sources.

## Actual prefix rejection and consumer-width tradeoffs — 6 December

The [causal prefix encoder](../../reports/2026-12-06-prefix-refinement.md)
preserves every historical S8 code and final result on all 48 operators while
avoiding 10.84%/10.33% of encoding visits relative to a zero-aware full-trial
lazy comparator. It evaluates 128-value chunks, stops on excess carries and
re-encodes the held original source into the exact A8 grid. Neither target
latency nor total inference energy is established by these value counts.

A global full-consumer-width budget also yields a measured point with fewer
encoding visits, fewer nonzero-weight repairs and lower pooled error than S8.
At ratio 16, two layers per input regress by up to 11.93%/14.46%, while fourteen
improve and eight are unchanged.
This is retained for a whole-model test rather than treated as uniform
dominance or rejected from local norms alone. All six ratios, compact-tail
packet costs, per-region errors and independent reconstruction are preserved.


## Width-budget regression components — 6 December 2026

The [four-case diagnostic](../../reports/2026-12-06-refinement-error-components.md)
replays both width-ratio16 regression layers on the two existing development
inputs. Activation-error energy grows in all four cases and accounts for
97.6–101.7% of increased observed squared error. The fixed-preparation cross
term is small and partly compensating in the two up_blocks.4.0.conv cases.
Loss of cancellation with persistent error is not the main explanation here.

An independent replay checks source grids, integer/final identities, per-region
component terms and a direct finite-reference affine decomposition. All outputs
match the prior experiment; no policy is changed. These four selected cases
are not unseen task validation, runtime-observer work or a new energy result.
Both reports, all compact component statistics and logs are preserved.

[Composed producer/online receiver and charged schedules](../../reports/2026-12-06-joint-producer-winograd.md)
verify all 48 historical operator outputs and price 384 schedules under shared
argument/result budgets. Encoded source can free weight-cache/cohort capacity,
but extra digit products and source preparation remain costs. A separate
encoding prepass or padded C32 source can lose the traffic comparison. This is
frozen-operator and conditional geometry evidence, not new full-network quality
or physical energy measurements.

## Source service and exact column retention — 6 December 2026

The [context-order inventory](../../reports/2026-12-06-context-source-orders.md)
separates stored source packing from receiving K256 and counts repeated cache
deliveries. Its hypothetical6×6 cohorts use recorded channel counts rather than
complete decoder execution. [Same-precision BF16 padding](../../reports/2026-12-06-padded-source-service.md)
improves cache placement in some cases without reducing direct full-cell bank
service; coded/raw comparisons must include that stronger layout control.

[Exact retained integer columns](../../reports/2026-12-06-producer-column-stream.md)
preserve all4,521,984 saved FP32 words and350,313 actual receiving products.
Alignment uses halve and additions fall by one third, but the INT16 cache adds
65,536,000 writes and131,072,000 reads. The simple source/intermediate logical
byte inventory doubles. Cache payload reaches128 KiB in these patches; neither
smaller operation counts nor hypothetical narrower widths establish lower energy.

Known nearest-upsample support remains a comparator, not a new sparsity finding.
The earlier [whole-model support scope](../../reports/2026-11-24-winograd.md)
records8.4514% potential zero-vector opportunities across its24-layer scope.
Equal-sized frozen patches per layer have a different weighting; their zero-row
fraction must not replace the complete-model denominator. Operator semantics
also distinguish an upsample convolution from an ordinary convolution of the
same shape when counting useful weight contexts.

## Equal-support memory comparison — 6 December 2026

The [supported schedule study](../../reports/2026-12-06-supported-winograd-schedules.md)
binds24 operators to nine contracts rather than eight geometries. The256px
C512→512 upsample convolution has nine active planes; six ordinary convolutions
of that same geometry have sixteen. Their weight-context inventories differ.
Both raw and encoded controls receive the known masks; all16 inverse retirements
remain. The2016 profiles/13,932 points pass an independent capacity/work/replay
audit, without new model execution or physical-energy measurements.

Compact source still reduces selected programming actions in high-channel cases.
At1024px C256, raw streaming already retains all nine weight banks; no context
saving remains. At512px C256, retaining producer INT16 columns reduces cache slots
from32 to1 in the minimum-context selection, increasing backing fetches32→3328.
A32-fetch column alternative exists with215 rather than100 spatial cohorts.
Frontend arithmetic reduction alone is therefore insufficient to select retention.
The encoded numerical policy still needs its separate complete-network gate.

## Unexpanded nearest-source control — 6 December 2026

The [virtual nearest study](../../reports/2026-12-06-virtual-nearest-source.md)
strengthens the preceding comparison: both raw and encoded controls keep input
before nearest2 replication. All120 matched streaming policy pairs then have
equal minimum programming counts for the five upsample convolutions. Earlier
expanded-source counts remain valid under their declared ownership; they do not
establish a quantization-specific advantage for these operators.

The720 profiles/2367 points pass independent address/capacity/replay checks.
Mapping/ports remain conditional and generic frontend/inverse work stays paid.
At512px C512, raw and encoded virtual streams both fetch36 weight banks under
the selected policy; encoded columns fetch2886. The ordinary convolutions of
similar geometry cannot use this projection. Preserve their surviving source/
weight-residency opportunities and test numerical quality there separately.

## Complete small CPU forwards and propagated digit cost — 6 December 2026

The [new comparison](../../reports/2026-12-06-cpu-sana-quantization.md) executes
complete128px/256px decodes from crops of one existing latent, modifying only
six ordinaryC512 residual convolutions. They account for25.236% of observed
dense3x3 MACs, not measured energy. CPU references repeat bit-exactly; the loader
allocates only318,446,342B of BF16 decoder state, with no encoder or downloads.

At256px, matched raw-postA8/W8 and producer-prePOT8/W8 yield58.033/57.601dB
against original BF16, while issuing786,432/1,234,728 vectors. At128px the
corresponding values are57.760/57.512dB and196,608/288,684 vectors. Both use the
same prepared weight banks. This closes a limited propagated numerical gate,
not population-level generation quality or a hardware-energy comparison.

Second-product frequency depends strongly on position in the residual block:
conv1 spans24.64–43.86% versus conv2 at78.18–82.80% in the256px run. The pinned
implementation has SiLU between those operations and RMS normalization/residual
after conv2, but that structure alone does not establish a causal explanation.
Resolution also changes frequencies. No whole-coordinate zero skipping occurs
in these six layers. Preserve this unfavorable work overhead alongside fidelity;
a fixed frozen-patch ratio does not describe the propagated workload.

The [source diagnostic repeat](../../reports/2026-12-06-source-statistics.md)
preserves all previous bits and work while recording current ranges/spreads.
At256px, producer inputs to conv2 have observed minimum−0.279296875, positive
maxima170–360 and71.9–78.6% negative values; conv1 inputs are more symmetric.
All six h6 source reconciliations use exact shifts with no changed encoded
values. Maximum cell-exponent spreads are3–5. Role, spatial statistics and
normalization must be distinguished before attributing HIGH rates to SiLU;
these correlated small crops do not define a universal layer precision rule.

## Fixed headroom in complete small decoder forwards — 2026-12-06

[Fourteen complete controls](../../reports/2026-12-06-propagated-headroom.md)
cover two reused latent conditions, with fresh CPU references and independent
saved-array/count audits. At256px, h1 reduces producer h6 issued vectors by
13.22%/10.31%, with image PSNR57.751/50.483dB against57.601/50.453dB. Raw
post-transform A8 uses fewer vectors in both cases; its PSNR58.033/50.225dB shows
that the fidelity ordering also depends on the condition. h0 loses substantial
fidelity. On condition0, h5/h6 preserve final bits; unused headroom is not a
physical-width saving. The non-monotone final error motivates matched local and
propagated error measurements, without identifying cancellation from these
outputs alone. Fixed settings, two conditions and small-resolution decoder-only
results do not establish a general adaptive policy, task quality or energy gain.

## Current-window source selection and consumer ownership — 2026-12-06

[Fifteen complete comparisons](../../reports/2026-12-06-dynamic-headroom.md)
now include current exponent-only, L1 and code-energy observers with globally
fixed1/16 and1/32 additional-alignment tolerances. Exponent-only/1/32 uses
1144868/1171328 vectors and PSNR57.859/50.531dB on the two256px conditions;
fixed h6 uses1234728/1237660 and57.601/50.453dB. Raw A8 remains cheaper in matrix
passes and dominates every producer variant on condition0's vector/image-MSE
comparison. This is neither an energy frontier nor a task-quality guarantee.
Thirteen saved-metadata audits independently replay150528 choices; fifteen
saved-output audits separately verify quality and product multiplicities.

The pinned Diffusers0.35.2 residual block retains its input for the final skip
addition, while its SiLU output feeds conv2. Current experiments preserve BF16
for that skip path. Compact feeder codes therefore do not establish removal of
the original block input; global representation/release claims need explicit
consumer and lifetime accounting. The observation follows the hash-bound library
source retained in the CPU reference, not a measured alternative graph rewrite.

## Writer-owned source placement and mixed routes — 2026-12-07

[Twenty-two complete comparisons](../../reports/2026-12-07-owned-source.md)
include nine exact writer/consumer placement pairs: outputs, input diagnostics,
gathered code/tag evidence and logical work remain identical. An eligible SiLU
writer can return only I8 codes/I16 tags to conv2; the residual block input remains
BF16 for its skip consumer. At512x64x64 the owned source retains2.03125MiB rather
than4MiB, excluding encoder scratch and other graph state. It still cannot fit
alone in2MiB arguments; original-size skip plus coded SiLU would require96.5MiB
before weights. Neither byte reduction establishes whole-graph peak savings.

On the second256px condition, exponent-only1/32 with producer input only for the
shared-source convolution uses906136 vectors/50.498dB versus1171328/50.531dB for
all-producer. That shared-only route has no writer-owned source; its work result
cannot be combined with another route's storage reduction. Raw A8 remains better
on both partial axes for condition0. Complete graphs, opposite routes, payloads
and all54 saved-evidence audits are retained in the linked campaign.

## Stronger complete decoder controls — 2026-12-07

[Current-range zero-point8 and sparse A9/S8](../../reports/2026-12-07-post-controls.md)
both improve final fidelity with the same 786432 array vectors on the two reused
256 px conditions. PSNR is 58.787/51.622 dB for zero-point8 and59.244/52.137 dB for
A9/S8, versus58.033/50.225 dB for symmetric A8. These controls improve both
image fidelity and matrix count over the preceding fixed-h1/exponent-only
graph-route assignments in these development cases; this is not an energy or unseen task-quality ordering.

Zero-point8 requires prepared weight sums and center correction. A9/S8 executes
two encodings and adds 177326592/157760512 B of logical W-row reads. Its sparse
corrections require 1.7616/1.5672 vector steps per array vector: even an ideal
one-step-per-cycle correction lane can become limiting. Physical ports, state,
burst handling and complete graph traffic must be paid before ranking energy.

All 48 frozen operators/two policies match 9043968 final FP32 words under the
declared direct source graph and early inverse. A failed initial reference using
a different FP32 source association is retained with its diagnostic; 19 operators
show 233189 changed legacy-source words. Three independent saved quality/count
audits and 53 affected tests pass. No checkpoints or models were downloaded.

## Degree limits, correction bursts and W-bank lifetime — 2026-12-07

[Complete S1/S2/S4/S8 controls](../../reports/2026-12-07-refinement-service.md)
retain all weak variants and compact ordered row streams. At 256 px, S4 has
PSNR 58.914/51.377 dB and 436544/278544 correction steps, versus
59.244/52.137 dB and 1385364/1232504 steps for S8. S4 exceeds zero-point8 on
condition 0 but trails it on condition 1. S1 slightly degrades condition 0 relative
to symmetric8 despite using very few corrections. None of these fixed limits
is a new selector or a guaranteed task-quality policy.

Conditional service projections preserve the actual selected codes and ordered
retirement. With 32 records and one correction-vector step per array period,
S4 completion ratios are 1.052/1.007 and S8 ratios are 2.017/1.772, relative to
their same-profile ideal arrivals. These are isolated subsystem projections,
not NPU timings. Source-early correction and matrix pipeline latency remain
necessary unimplemented controls. Unfinished corrections either pin old W
banks or require draining before replacement; zero-correction results can also
wait behind them. Queue bytes alone do not prove complete ARG/RESULT fit.

Three independent saved-evidence audits cover 1769472 source decisions,
3096576 output words and 10616832 logical rows. All 84 affected tests pass;
the event simulator matches independent tick stepping on 216 random synthetic
configurations. Data, all 84 conditional profiles and resource logs are retained
in the linked capsule; no new model/checkpoint copies are added.

## Source-early corrections and causal joins — 2026-12-07

[Early-join projections](../../reports/2026-12-07-early-join.md) now separate
source correction launch from LOW matrix latency and drain each selected
materialized layer before its successor source is available. The original
preavailable-source stream remains a diagnostic, with a regression showing why
later work must not hide an unfinished earlier layer. No new NN execution is
needed: codes and retirement order remain unchanged.

At one correction step per array period, zero context gaps and 64 periods of
LOW latency, S4 needs 3220992/22528 B peak held-vector payload on the two inputs.
Its summed selected-operator ratios are 1.00804/1.00000, so the aggregate ratio
does not establish local memory fit. Ready HIGH results replace some LOW
waiting; they still require storage. Copying required W rows can reduce bank
pinning, but adds scratch writes/reads and does not resolve every result-buffer
overflow. Actual bank ports, scale/inverse work, shared arenas and native
matrix timing still require separate implementation evidence.

All 144 causal profiles, 864 per-layer projections, the 144 unpartitioned
diagnostics and complete transform-plane statistics are retained. The model
matches independent tick stepping on 216 random configurations; all 55 affected
tests pass. These are conditional state requirements, not measured NPU timing,
energy or a new precision algorithm.

## Coupled current-range / carry policy — 2026-12-07

The [complete cropped-decoder comparison](../../reports/2026-12-07-coupled-decoder.md)
executes the existing zero-point8/symmetric9 hybrid on six ordinary C512
convolutions. Its S4/gain1 variant reaches59.110/52.326 dB on the two256 px
development conditions, versus58.787/51.622 for zero-point8 and59.244/52.137
for symmetric9/S8. S4 uses436652/278424 sparse vector steps,68.48%/77.41% fewer
than old S8, but adds607216/671420 offset-correction vectors. S8/gain1 has
slightly improved quality with essentially unchanged sparse work plus offsets.
All weak gain1.5 comparisons and the128 px pilot remain saved.

An offset multiplies a center by prepared column sums; a sparse repair
shift/sign-adds a weight row. Their costs cannot be equated. Each layer needs
32768 B of prepared sums, with separate cached/uncached read controls. Both
source encodings are actually executed. Prior S4 queue results omit this offset
service and therefore cannot be reused as timings for the hybrid. All source
rows pass the gain1 range gate here: degree and the coarse fallback do the work.

All seven cases per probe and three independent saved-evidence audits are in
the linked capsule, with compact typed range/degree observations and final
arrays. Seventy affected tests pass; no weights or full source tensors are
copied. Quality concerns these two prior cropped inputs, not new generation
trajectories, FID or measured chip energy. The hybrid remains a candidate for
paid frontend/offset/sparse comparison rather than established PhD novelty.

## Exact carry recoding screen — 2026-12-07

The [fixed-code screen](../../reports/2026-12-07-centered-carry.md) retains the
old S8 source mask on48 frozen operators. Integer midrange recentering removes
3.62%/4.09% of source HIGH positions; charging two comparison units per offset
reduces the score advantage to2.08%/2.26%. Even exhaustive/2 gives only3.61%/
3.89% before search cost. Exhaustive/0 improves sparse counts more by treating
offsets as free, a weak control. These are source-row statistics before
output-width replication, not receiver-energy shares.

All original codes reconstruct exactly, with no changed precision choices or
new NN forward. The campaign cannot inherit quality/traffic from the separate
full-decoder hybrid. All12 variants,48 decision containers and the independent
histogram audit are retained;17891328 source values/933888 decisions checked,
28 tests pass. Keep as a small conditional component, not the leading topic.

The six modified ordinary C512 convolutions account for22.1713% of the existing
decoder dense MAC denominator. Their shares of the two-step one-branch
SANA-Sprint modeled denoiser-plus-decoder MAC count are15.4340% at256 px and
17.4849% at1024 px; [shape calculation](../../reports/statistics/2026-12-07-coupled-scope.json).
These are scope checks, not energy shares or1024 quality results. A reduction
in their HIGH repairs is a component improvement within that limited scope.

## Repair-service admission: full decoder negative result — 2026-12-07

[Fresh complete cropped forwards](../../reports/2026-12-07-service-decoder.md)
do not support the first service-only rule as a leading quality/work optimization.
All four half/one-rate capacities8/32 trail zero-point8 on both256 px inputs
in both raw MSE and image PSNR. One-rate/capacity8 gives58.622/51.331 dB with
523748/528880 repairs, versus fixed S4 at58.914/51.377 with436544/278544 repairs.
The queue cap protects service but does not establish improved precision selection.
Zero-point8 pays offset work; lower quality alone does not prove energy dominance.

One source decision is shared across four output panels with every repair and
full panel drain paid in the declared schedule. Both encodings are actually
retained in the oracle; no packed hardware codec/whole-memory/energy result
is established. The frozen same-source diagnostic shows rejection of many
cheap rows while accepting expensive rows, without proving final-quality cause.
All nine cases per probe, three independent audits and83-test log are saved;
no model/source tensor copies. Next broaden operator scope and quality/work
criteria rather than tune another capacity on the same conditions.

## Broader ordinary C512/C256 scope — 2026-12-07

The [12-layer comparison](../../reports/2026-12-07-ordinary12-decoder.md) selects
full-support/full-K256/N128 convolutions by contract geometry, with no activation
calibration. Derived coverage is44.3425% of decoder dense MACs; this is not an
energy share. Fresh full cropped forwards retain every control and changed
trajectory. The old six-layer default passes a separate output regression.

Hybrid S4/gain1 reaches57.729/50.912 dB on the two256 px inputs, versus57.479/
50.199 for zero-point8 and58.018/50.935 for S8. It reduces sparse steps from
2714408/2479958 to748924/538290, while adding1269854/1354826 affine offset
vectors and retaining both encoders. Condition1 raw MSE slightly favors the
hybrid although its image PSNR is lower; neither scalar is population accuracy.

LOW vectors double relative to the six-layer scope, but source values per
encoding triple to150994944: the C256 stage has larger spatial maps and fewer
N panels for reuse. Prepared sum inventory falls from32768 to8192 B per layer.
Frontend visits and offset/sparse memory costs therefore need joint evaluation.
Four audits and69 affected tests pass; no native INT8, chip energy, new-prompt
quality or1024 numerical result is established. C128 short reductions and
nearest virtual-source controls remain distinct applicability cases.

## Shared binary precision frontend — 2026-12-07

The [48-operator screen](../../reports/2026-12-07-nested-binary-precision.md)
executes one round-to-odd source decode followed by exact binary8/9-bit queries.
It reuses the established codec with an explicit11-bit domain, not new rounding
mathematics. All source codes and binary output operators pass an independent
direct-rounding/dense-integer audit;47 affected tests pass.

Binary S4 reduces pooled error19.59% versus arbitrary S4 but improves only6/48
operators and increases repairs74.41%. Binary S8 loses every local quality
comparison. Retain the negative modes and per-capture/per-operator records;
pooled error is magnitude-weighted, not population accuracy or robustness.

Binary S4 has pooled error near the inherited affine/hybrid controls, removes
their offsets and one FP32 normalization encoder, but adds sparse work. This
supports a small fresh-network discriminator, not a practical-benefit claim.
The oracle still materializes full arrays; proposed352 B/K256 carrier plus
headers, source retention, integer queries, packing and service all need costs.
This changes post-transform coding and does not reduce GENERAL traffic by itself.

## Shared binary full-decoder gate — 2026-12-07

The [complete nine-case comparison](../../reports/2026-12-07-binary-decoder.md)
executes binary8, legacy S4 and zero-HIGH-admitting S4 through all12 selected
ordinary convolutions. On the two256 px inputs, Z0 gives57.261/49.978 dB,
below zero-point8 at57.479/50.199 and the hybrid at57.729/50.912. Raw MSE also
trails zero-point8. Z0 needs1877640/1780402 sparse steps and240/228 MB of W-row
reads. Different encoder/offset costs prevent an energy-dominance inference.

Zero-HIGH fine choices affect about1% of source rows. They improve both256 px
outputs but degrade the128 px pilot, and downstream repairs rise318/1466 steps
on the256 px inputs. A locally repair-free nested-grid improvement therefore
does not freeze global work or guarantee final quality. All old controls replay
exactly; three saved-evidence audits and130 affected tests pass.

Retain the source-sharing component and selected-grid metadata, but do not
promote this binary policy as the leading quality/work combination. Test source
sharing independently of binary-scale coarsening before more format sweeps.

## Shared arbitrary-scale normalization — 2026-12-07

The [48-operator receiving gate](../../reports/2026-12-07-shared-normalization.md)
keeps arbitrary current scales and shares one FP32 reciprocal/multiply stage
through the existing round-to-odd carrier. Both direct matched queries and all
new receiving outputs reconstruct independently;63 affected tests pass.

Pooled error stays close to old divided S4/S8, with0.93%/0.57% more sparse work.
Only23/48 S4 and24/48 S8 operator errors improve. Coarse codes differ in3013
positions; the fine grid/normalization change affects2218237 code positions.
Similar error does not permit reusing old complete-network quality or bits.

The new source pays one FP32 product per value, a scalar reciprocal per row,
carrier conversion and two integer queries. It is not the cheaper bit-only
binary source, nor a physical packed pipeline. The frozen graph sums K groups
before inverse transformation; a fresh complete early-inverse decoder run with
strong affine/hybrid controls is still required. Retain the component without
claiming standalone format/rounding novelty or whole-system energy savings.

## Shared normalization complete pilot — 2026-12-07

The [complete128px comparison](../../reports/2026-12-07-normalized-decoder-pilot.md)
executes normalized8/S4/S8 through all12 selected ordinary convolutions and
actually reproduces six older controls. New S4/S8 give57.119/57.753dB, versus
57.171/57.861 for old S4/S8 and57.013 for zero-point8. Sparse work rises1.62/
0.98% over old S4/S8; one paid FP32 normalization replaces two independent
encodings, with carrier conversion and two integer queries still counted.
S4 W-row reads24.23MB differ from the zero-point prepared-sum/cache path.

The pilot passes the independent saved-quality/row ledger audit and105 related
tests. Normalized8's image PSNR improves slightly while raw MSE worsens versus
raw8; keep both metrics. A256px run was terminated by the live host-space guard
during S4; its partial evidence is preserved explicitly, not treated as a final
adaptive result. The second condition was not started. Keep the frontend as a
component without inheriting unmeasured256px quality or physical energy gains.

## Nonmatrix stage demand — 2026-12-07

The [typed stage profile](../../reports/2026-12-07-post-control-stage-demand.md)
checks18 completed control cases/216 layer records and their historical source
hashes. The shared-S4 pilot averages488 FP32 additions and352 FP32 products per
issued array vector before integer queries and other omitted work. Dedicated
stages can overlap; a single shared128-lane unfused issue model instead needs
7.044 issue slots per nominal vector interval. This is not target timing.

Input retention can lower transform additions from3S to2S, but a full FP32
first stage costs64UK bytes and one retained column16UK bytes for U windows
and K source channels. At U64/K256 these are1MiB/256KiB. Old source fingerprints
match horizontal retention and rematerialization on all48 frozen operators;
no new neural trajectory or universal arithmetic claim follows. Do not rank
policies by correction count while leaving transforms, scales, encoders or
shared vector service unpriced.

## Common-K granularity and output placement — 2026-12-07

The [eight-control frozen study](../../reports/2026-12-07-common-k-factor-controls.md)
checks six C512/O512 sites on two saved captures. All original affine8 outputs
match the older receiver proof bitwise. Common activation/weight scales raise
pooled output SSE43.0%; common nested8/9-S4 raises it49.5%. Both lose on all
twelve operators. These are operator results, not final image-quality estimates.

Keeping both local quantizers and moving inverse after K accumulation preserves
error essentially unchanged while lowering restricted output-stage scalar
counts10.3%. Common weights alone with local activation scales lower that count
24.1%, paying9.8% higher pooled SSE. Scale sharing and late inverses are known
controls; do not present either as the dissertation contribution by itself.
All modes retain the fixed LOW-array output traffic. Full-K affine SUMW needs
INT32, so halving its context count does not halve bytes. Encoders, sparse/
offset work, physical buffers, memory ports and total energy remain separate.

## Raw LOW partial-vector widths — 2026-12-07

The [streaming width inventory](../../reports/2026-12-07-convolution-low-partial-widths.md)
observes98,304 N128 LOW-product frames per control across the same twelve frozen
C512/O512 cases. With local affine8/local-W8, only0.9481% fit INT16; most need
17–19 signed bits. INT16/INT24 plus1B per-row tags saves only0.0556% versus fixed24
before physical costs, and independent64B row alignment makes it16.35% larger.
Source common-power-of-two factors provide no narrowing on these rows.

All prior outputs, work and metrics reproduce. Other quantizers can have more
narrow LOW products while substantially worsening receiving error; keep that
quality change separate from lossless storage. Widths are measured before HIGH,
affine offsets, scales and inverse/K retirement. No fixed512B array-port saving,
new network trajectory, or universal transformer/convolution distinction follows.

## Executed compact source and late inverse — 2026-12-07

The [compact-cache streaming proof](../../reports/2026-12-07-compact-source-streaming-inverse.md)
matches all source/header identities and receiving outputs/work/metrics on the
same twelve C512/O512 frozen cases. It prepares536,576 bytes of signed8 source
codes/headers once and reuses them across four N128 panels. Window-local retained
horizontal transforms preserve the current quantizer contract.

The declared ARG reservation is1,753,856 bytes including disjoint BF16 sources,
weights, scratch and an explicit512KiB extra scenario reservation. Eight inverse
planes plus declared provider scratch require331,776 RESULT bytes. These local
capacity checks do not prove ports, actual scratch allocation, graph residency,
target cycles or energy. A larger all-coordinate cache can shrink cohorts or
displace weights, and an inverse with fewer adds can introduce more copies.
Keep the existing six-plane/current-column-cache schedules as strong controls.

## Matched row schedules and RESULT events — 2026-12-07

The [row-streamed comparison](../../reports/2026-12-07-row-streamed-inverse-traffic.md)
executes six-plane early and seven-plane K-first inverses with identical compact
sources, two collector vector registers and one weight bank per context. Every
schedule matches its prior output/work/metric identities on all twelve cases.
Logical RESULT read/write byte-actions fall226.49MB→163.58MB (-27.78%), while
the declared RESULT reservation grows201,728→234,496 bytes per panel cohort.

Weights remain1,536 contexts across the cases, and fixed FP32 array egress is
unchanged. An independent symbolic audit checks per-plane counts and ordered
trace hashes; deliberate trace/count corruptions fail. Thirty-seven tests pass.
These are serialized logical stage events, not physical bank activity or chip
energy. G1 has no access reduction; the real receiving cases here have G2.
Provider/correction work and source/cohort/weight-retention tradeoffs remain paid.

## Same-affine source lifetime controls — 2026-12-07

The [current-source proof](../../reports/2026-12-07-current-affine-source-lifetimes.md)
executes direct/current-column affine8 preparation inside matched early/late
receivers. All four variants preserve their own previous twelve-operator output
bits. ARG reservations fall from1,753,856 to1,217,280–1,351,424 bytes for the same
conservative disjoint patches and512KiB extra scenario reservation. Early columns
retain one K group, late columns both; those footprints are not interchangeable.

Encoding/range work repeats across four N panels:25,165,824 encoded values versus
6,291,456 for full caching. Current-column transforms cost4x and direct transforms
6x the full-cache additions. Fixed cohorts still use the same weight contexts
and array egress. This establishes exact numerical alternatives for subsequent
joint scheduling, not target energy, final-network quality or an unconditional
advantage of source rematerialization. Physical line/register reuse and stronger
weight residency remain required controls. All statistics and source are retained.

## First-panel range headers — 2026-12-07

The [cohort-header proof](../../reports/2026-12-07-cohort-header-reuse.md) preserves
all four current-source receiver variants on the same twelve frozen operators.
A12,288-byte current-cohort header table reduces range-observed values4x;
encoding remains4x full-cache preparation, with transforms still repeated.
Column header writes fall but encoder reads rise: total logical column-cache
read/write bytes are unchanged. This corrects the interpretation of repeated
range work as unavoidable; it does not prove a system energy gain. Headers
apply only to the same immutable source, with fresh state for a new cohort.

## Compact hybrid receiver composition — 2026-12-07

The [packet composition](../../reports/2026-12-07-compact-hybrid-composition.md)
reuses the established current-range affine8/symmetric9 selector on the same
twelve frozen ordinary C512 cases. All source and integer/source-scaled
boundaries match; late inversion matches all twelve previous final outputs,
while early inversion follows a different declared FP32 graph. Cache555,008B
and aligned ARG1,772,288B fit the scenario capacity. The source still pays two
encodings, and HIGH corrections, affine centers and scaling remain substantial.
No new full-network trajectory or hardware energy is measured. Failed runs,
all intermediate complete statistics and independent audits remain archived.

## Shared affine half-step refinement — 2026-12-07

The [new frozen comparison](../../reports/2026-12-07-shared-affine-refinement.md)
retains exact existing affine8 coarse codes while obtaining a bounded half-step
fine query from one normalization. On the same twelve operators, pooled output
SSE falls22.29% versus affine8 and8.79% versus the old two-DIV hybrid; three cases
worsen slightly against that hybrid. Source divisions halve and sparse steps
fall40.47%, but affine correction vectors rise16.73%. Coefficients up to±2 are
new to this fine policy; old packet/arena and network-quality results do not
automatically transfer. All statistics and an independent24-group query/work
audit are archived. This is a promising local candidate, not energy proof.

## Broader shared-affine source portability — 2026-12-07

The [48-operator source study](../../reports/2026-12-07-shared-affine-portability.md)
retains both development inputs and all original source/affine identities.
Pooled source error improves2.26/2.41% against affine8 but worsens0.59/1.51%
against the old two-DIV hybrid. HIGH entries fall and offset rows rise.
This source-only comparison includes different operators and metrics from the
favorable twelve-receiver comparison; it is not a contradiction or full-network
quality result. Positive-zero restoration matches all original transform hashes;
the18 initial sign-of-zero mismatches and both preflights remain visible.
## Endpoint-coded source refinement — 7 December

The [same48 frozen SANA post-F2 operators](../../reports/2026-12-07-endpoint-refinement.md)
gain only0.67% in pooled source SSE from endpoint admission versus shared
half-step admission. HIGH entries rise22,371 to27,887, offsets remain57,827,
and the proposed extra carrier read is19,794,336B before output-panel fanout.
No decoder trajectory is changed. The small quality change does not currently
justify the extra mechanism; keep this unfavorable cohort when evaluating
the much larger LTX FFN source gain. Header-derived endpoints, receiving
error and a characterized physical schedule remain unverified.

The [header-derived follow-up](../../reports/2026-12-07-header-endpoint-receiver.md)
preserves every endpoint source selection/error while removing the deferred
carrier pass from the proposed schedule. It pays additional header division
and all-row tail counters. This improves the dependency schedule but does
not improve SANA's previously weak error tradeoff; no new decoder output or
physical energy measurement is produced.

## Matched shared-query retention — 2026-12-07

The [compact-query study](../../reports/2026-12-07-compact-query-retention.md)
selects fine queries for9,301/77,824 post-F2 source rows. An exact joint10
carrier saves2.79% versus matched selective quarter12 storage including its
recorded directory/mode/zero bytes; independently aligned row transfers do
not change. A more expensive complete center oracle admits2,645 additional
rows but changes pooled source SSE by only about0.60%. This is a source-only
bound on the frozen operators, not a full-decoder quality or energy result.

## Exact correction reuse — 2026-12-07

The [INT16 cache screen](../../reports/2026-12-07-narrow-carry-cache.md)
retains separate transform-plane/channel-group contexts over sampled windows.
Its degree3 result cache saves 1,942 of 27,887 sparse vector steps, but total
payload transfers rise from 3,569,536B to 5,011,840B after fills/readbacks.
This distinguishes arithmetic reuse from a demonstrated memory-energy gain;
complete image-raster order and physical memory-action prices remain separate.


## Cross-domain digit screen and certified narrow reconstruction

The [spatial-residual comparison](../../reports/2026-12-07-cross-domain-winograd-digits.md)
uses48 old operators/two captures and76 common source groups. LOW6 saves about20%
of array vectors against the strong transformed-digit control, but raises
weight-row uses from158,792 to24,856,606 even with optimistic one-byte spatial
weights. LOW8 saves almost no array work. All integer contribution checks pass;
the current variant is deprioritized on data-service grounds, not discarded.

The [INT32 receiver study](../../reports/2026-12-07-compatible-int32-receiver.md)
certifies all4,864 source windows per mode using source-only positive sums.
Actual direct/one-axis/Winograd replay over270 groups preserves every historical
integer group and final FP32 output while retaining INT32 partial arrays. This
removes an INT64 reference-storage penalty; it does not halve an existing
four-byte memory model or prove physical energy savings. No complete decoder
trajectory/image-quality acceptance or new model/tensor copies are introduced.

## Integer reconstruction and result residency — 7 December

The [streamed integer inverse](../../reports/2026-12-07-compatible-integer-stream.md)
preserves all 270 historical integer groups and 4,521,984 final FP32 words across
the 48 frozen operators. Scaling complete spatial groups reduces that stage's
conversions and weight-scale multiplications from sixteen to four per window,
output channel and group. The conservative collector separately retains six
INT32 planes and four FP32 sum planes, versus the existing six-plane scaled-FP32
control. Its implemented matrix product provider adds another coordinate plane.
This work/scaling-versus-residency tradeoff has no measured target energy or
full-decoder quality benefit; exact mode invariance alone does not select a
practical optimization.


## Shared-code mixed inverse and packed prefix state

The [matched inverse study](../../reports/2026-12-08-mixed-inverse-state.md)
compares integer, mixed and early-scaled collectors on48 old frozen operators.
All4,521,984 output words of packet-backed state match the dense mixed collector;
full-integer historical identities also pass. The mixed collector retains two
INT32 plus four FP32 planes, converts/scales half as many values as the early
control, and changes220 BF16 stores relative to the integer control. Additional
arithmetic L2 is5.22e-8 of original-reference norm; existing quantization L2 is
about2.07%. This is not a changed full-decoder or final-image quality check.

Actual state packets support zero/INT16/INT24/INT32, with wide fallback verified
on adversarial tests. Removing a dead write benefits both storage paths.
Adaptive payload improves29.30% over zero-gated32 but only5.73% over the stronger
zero-gated24/fallback32 control. Logical panel state peaks are89.06–92.06% of
dense six-plane state, without a bounded physical arena/fragmentation proof.
512-byte alignment can erase transfer savings. Generic bank-address witnesses
separate shared-row and independently addressed layouts; fixed FP32 array return
and metadata/codec service still apply. No new quantization identity or hardware
energy/latency result is established.

## Current scale-sharing axes and a prepared-bound counterexample

The [axis-sharing study](../../reports/2026-12-08-axis-scale-sharing.md) reuses the
same 48 frozen operators and native INT8 products. Current range guards reduce
scale-vector work by 19–36% for the two reported thresholds, while matrix vectors
and fixed FP32 returns remain unchanged. Axis-shared weight quantization causes
most additional error; row sharing has the better quality tradeoff here. These
are local operator results, not full-decoder or final-image quality checks.

A current-source L1 observer offers no narrower byte widths than prepared-weight
bounds in any tested policy: all active shared prefixes use 24-bit vectors.
The extra runtime reduction is therefore deprioritized. Packing additionally
needs type conversions on the existing FP32-return interface, and physical
bank/codec costs remain unknown. All statistics and stronger controls are retained.

## Executed known-zero inverse and shared scale formation

The [supported-inverse controls](../../reports/2026-12-08-supported-inverse.md)
preserve every frozen sequential FP32/BF16 output while reducing inverse additions
by24.37%. This benefits all policies. Reusing the current/prepared scale product
adds only about1e−8 relative arithmetic discrepancy for the working guards, but
changes70–175 BF16 words at R2/R4 depending on axis. These are local operator
results, not complete decoder quality or a new algorithmic identity. Shared-ALU
work falls; independent pipelines can hide all scale-stage service differences.


## Raw/scale lifetimes and support stability

The [raw/scale lifetime study](../../reports/2026-12-08-raw-scale-lifetime.md)
retains exact matched outputs on both axes, all48 frozen operators and complete
cropped forwards over24 selected layers. One raw plane plus a typed raw/scale
cache keeps six main planes and the previous22.03% modeled return reduction,
without reducing array products. Dense state-access events fall from eight to
six under the declared bypass/cache model; target energy is unmeasured.

The finite FIFO study exposes the same five vector multiplies per four ordinary
array vectors: sufficient declared VPU service avoids dense backpressure, while
one multiply slot per abstract tick limits throughput. This is not chip timing.
Across two frozen captures per layer, support and aggregation eligibility are
unchanged despite different codes/scales. These samples therefore provide no
observed input-aware support-dispatch benefit over a static choice. Dynamic
range scaling remains distinct; broader input/model generality is unproven.


## Strong BF16 controls on the complete cropped scope

The [BF16 control comparison](../../reports/2026-12-08-bf16-controls.md) runs F2,
F4 and one-axis convolutions on the same24-layer128px decoder scope. F4/BF16
PSNR50.8544dB slightly exceeds local INT8 F2's50.3047dB on this one crop, with
9.17% fewer modeled array vectors but16.50% more returns and4.68x cohort weight
program bytes. F2/BF16 reaches56.2250dB at higher array/return demand. These are
conditional quality/resource tradeoffs, not target energy or population quality.

The BF16 implementation retains coordinate sums before the inverse; it is not
the six-plane inverse. F4's old/new frozen arithmetic references differ more than
F2's, and an isolated diagnostic changes many transformed BF16 weight codes
through preparation association alone. Validation must fix this boundary before
ascribing every accuracy change to the runtime quantization policy.


## Quadratic F4 with current INT8 source scales

The [classic/quadratic F4 study](../../reports/2026-12-08-quadratic-f4.md)
reproduces all48 exploratory operators and evaluates all24 selected dense3x3
layers on the old128px decoder crop. Quadratic INT8 F4 reaches49.6809dB versus
42.4651dB for classic INT8 F4 and50.3047dB for local INT8 F2. It reduces array
vectors24.28% and fixed returns2.89% against local F2, while increasing cohort
weight programming3.01x and scalar dequantization work. Maximum error is smaller,
but PSNR is lower: there is no universal quality or energy dominance.

This path retains49 coordinate sums before inverse transformation. Coherent
46-product complex Winograd is a required stronger comparator; independent
coordinate rounding does not automatically preserve its reuse identities.

## Coherent complex F4 control, 2026-12-08

[Complete current-input factorial](../../reports/2026-12-08-coherent46.md)
compares known complex F4 with independent live-source and prepared-weight sum
guards on the same128px/24-layer scope. PSNR rises48.0164->49.5461dB when both
change; weight-only gives49.2402dB, so the gain is not solely dynamic activation
adaptation. Quadratic49 gives49.6809dB. Coherent46 uses656,880 array/fixed returns,
2.84% fewer than quadratic49, but60% more materialized main state and6.12% more
all-row scale multiplies. Frozen48-operator ordering reverses: coherent46 issues
more vectors there because zero support differs. All statistics and weak cases
are retained; no whole-energy, population-quality or new-transform claim follows.

## Common-budget context comparison, 2026-12-08

[Retention/cache sweep](../../reports/2026-12-08-convolution-residency.md)
reuses current24-layer headers without rerunning the network. Under the declared
2MiB ARG/result contract, F2 cache-up-to16/MRU reduces useful backing code reads
22.84% relative to one slot, but increases padded PE programming13.95% as the
largest cohort shrinks96->77 regions. These are separate events; prepared backing
placement and physical ports remain unspecified. Complex46, quadratic49 and
BF16 F4 controls and all2,718 scenarios are retained. Inherited numerical quality
is not a new measurement for regrouped or mixed policies. Source-only compression
and main-state compression have different capacity opportunities.

## Narrow Winograd coordinate state, 2026-12-08

[Actual16-bit backing and column inverse](../../reports/2026-12-08-coordinate-state.md)
retain current INT8 quadratic-F4 inputs/products while storing coordinate sums
as FP16 or BF16 after FP32 updates. Complete128px PSNR is49.6645dB for FP16,
versus49.6809 for original FP32 and49.0584 for BF16 state. Both FP16 inverse
controls match final words, all24 layer trajectories and complete current
headers. The column version's owned internal arrays peak at569,344 bytes
versus970,752 for full widening. Array/fixed returns stay676,104. Narrow logical
state bytes halve, but late codec placement can increase the selected traffic
ledger3.11% after initialization writes are included; physical packing/ports and whole energy remain open. No new models
or output tensor archives are added, and this fixed-format control is not a new
adaptive-state policy.

[Conjugate-packed coordinate state](../../reports/2026-12-08-packed-complex-state.md)
combines known36-real storage with FP16 and a real-only inverse. At R16/N128,
owned internal workspace is483,328B versus569,344B for quadratic49 FP16, while
complete128px PSNR is49.5170 versus49.6645dB. All46 real product forms and fixed
returns remain paid; late state-codec placement can erase the selected traffic
saving. Full current trajectories differ from the original complex inverse.

[Current-product service](../../reports/2026-12-08-coherent-service.md)
audits every existing current header and exercises72 finite update schedules.
A support-only gate could omit30.56% of updates in five convolution calls,
but only5.90% of all coordinate updates. These are opportunity/resource
bounds; the receiver remains ungated and hardware timing/energy is unmeasured.

[Typed storage and current contexts](../../reports/2026-12-08-typed-convolution-storage.md)
compare seven numerical policies across4,834 conditional memory/cache scenarios.
At2MiB per arena, padded source and one RHS slot, packed FP16 cuts PE program
bytes9.93% versus packed FP32. LocalF2 still programs fewer weights while issuing
more array vectors; additional cache slots can lower fetches while increasing
programming. These are separate events without chip energy/timing claims.

[Ordered column retention](../../reports/2026-12-08-ordered-column-state.md)
keeps the existing typed recurrence and literal inverse operation order while
releasing each column after all K contributions. All final words,24 layer
trajectories and591 complete current headers per format match the prior global
packed control. FP16 owned core drops236RN->124RN; under the declared2MiB arenas,
one-slot padded PE program bytes drop565,936,128->360,677,376. More cache space
can worsen both programming and fetches by shrinking cohorts. All46 input forms,
three fixed returns, unchanged state initialization/conversion work and spatial
partial traffic remain paid. This is a known-dataflow control, not a new
quantizer or an established whole-energy improvement.

[Single-row inverse and finite service](../../reports/2026-12-08-rowwise-column-state.md)
reduce FP16 internal arrays to92RN+32N with unchanged global-control words,
24 layer trajectories and591 complete current headers per format. At the same
conditional2MiB budgets, one-slot padded program bytes reach322,469,888 versus
360,677,376 with whole-cohort vertical buffers. The finite update/inverse
witnesses charge registers, conversions, spatial transactions and independent
ports. More engines do not help a cohort with insufficient rows; these abstract
service opportunities are not chip timing or achieved energy improvements.

## Executed cohorts with joint storage reservations

[Joint-budget execution](../../reports/2026-12-08-joint-cohort-execution.md) uses current operator geometry to choose actual cohorts for three FP16 inverse layouts under matched2MiB arenas,32 return packets and four row engines. All complete24-layer trajectories, canonical activation codes/scales and final words match. Single-row storage uses116 cohorts versus136 for whole-column and206 for global packed; projected padded weight programming is332,529,664 /370,737,152 /565,936,128 bytes respectively. Native context requests are observed, hardware transfers are replayed; finite service is checked at the actual92-region maximum. No whole-model energy or physical bank result follows.

## First-contribution initialization control

[First-write accumulation](../../reports/2026-12-08-first-write-control.md) preserves words, encodings and inverse arithmetic on48 old frozen operators across three state formats. Under explicit current-header consumer schedules, omitting payload initialization and the first state read reduces the92-region strict sum from15,514 to12,250 abstract opportunities after paying shared zero handling. A separate capacity1 zero unit is slower. These are frozen numerical and finite consumer controls, with512 extra predicate bytes and a control port, not a new current full-model forward, quantizer or chip-energy result.

## Complex source equality and the signed baseline

[Equal-row and fixed signed controls](../../reports/2026-12-08-coherent-equality.md) reduce656,880 to639,216 array vectors on the same complete24-layer128px decoder crop. All omissions occur in five resolution-increasing calls; ordinary calls gain none. Reconstruction preserves all original codes/scales, trajectories and final words, but costs18,227,520 comparisons plus reductions/flags. The known fixed difference form obtains the same vector/request counts through ordinary zero gating, without the extra detector, and measures49.943808dB versus49.516975dB pixel PSNR. This input supports the fixed signed form as a stronger comparator, with no universal quality or physical-energy conclusion.

The [partial-product probe screen](../../reports/2026-12-08-partial-product-probes.md)
retains a three-operator local A4/A6 study. A6 has local headroom with a known
mean-remainder correction, while sampled causal policies violate their local
budgets. These encoded-product results are separate from complete-decoder pixel
metrics and do not establish task quality or physical energy.

The [source switching screen](../../reports/2026-12-08-switching-aware-rounding.md)
compares bounded-error rounding with lossless bus inversion on thirty saved
source families. Encoded bus transitions and decoded operand transitions behave
differently; source error increases, and no whole-decoder quality or hardware
energy improvement is established.

The [exact-code delta follow-up](../../reports/2026-12-08-exact-code-deltas.md)
separates evenly sampled transform tiles from true neighboring direct windows.
After crediting 4,324 repeated rows to the baseline and using its smaller mode
format, narrow deltas save another 214,392 operand bytes in the local direct
sample. This is separate from unique-pixel storage, full-model execution and
physical energy; the complete source statistics retain both favorable and weak
regimes.
