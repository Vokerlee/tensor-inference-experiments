# Packed integer inverse roles: exact outputs and conditional traffic savings

Compatible Winograd-domain scales permit selected inverse sums to be computed
inside an existing INT8 product. The executed reference reduces modeled fixed
array returns while preserving the previous quantized network result exactly.
It also duplicates useful products and operands. The measurements establish
numerical feasibility and expose traffic crossovers; accelerator energy, speed
and a new filtering algorithm are not established.

## Products, source-only decisions and unchanged arithmetic boundaries

For one oriented F2 inverse column, let `P_i = q_i U_i`, where `q_i` is an
activation-code row and `U_i` is its prepared weight-code matrix, for coordinate
`i = 0, 1, 2, 3`. The two inverse outputs before scale application are
`A = P_0 + P_1 + P_2` and `B = P_1 - P_2 - P_3`.
The [previous source grid](2026-12-08-isolated-axis-inverse.md) either retains
independent activation scales, shares all four, or isolates one coordinate and
shares the other three. This experiment retains that grid and prepared weights.

With `C = 128` channels and compatible scales, concatenate coordinates 0 and 2
into one K256 product, and coordinates 3 and 2 into another. Compute coordinate
1 once. Its return serves both outputs. Full sharing therefore needs three
returns rather than four after common-tail reuse is credited. Isolating
coordinate 1 uses the same prepared packet contexts, but scales and scatters
its contribution separately. Isolating coordinate 2 has a corresponding plan.
The packed plans perform `5 C` valid products per output instead of `4 C`.
At C256, common-tail reuse recovers four returns, so this guard rejects packing.

A fixed lookup table derives admission from channel class, current sharing
mode, isolated index and four code-zero flags intersected with prepared-weight
support. It has 1,024 Boolean entries: 128 bytes if bit packed, 1 KiB in the
NumPy reference. No calibration data populate the table. Known-zero omission
helps both paths. Rejected packing retains the selected grid and executes
ordinary coordinate products; it does not silently requantize independently.

The bank proof covers a declared 256-byte-bank, single-read variant: coordinates
0/3 occupy one half and 1/2 the other. The accepted C128 pairs access disjoint
halves. This is a proposed placement/interface, not the target's unknown bank
organization. Compaction, routing, metadata and implementation cost remain paid.

The receiver retains two raw prefix planes and four spatial FP32 planes.
Bounded integer sums are exact under `3 * 127^2 * 256 < 2^24`; scale application
and spatial accumulation preserve the previous FP32 boundaries and order.
Independent-scale fallback retains coordinate order. The bound assumes the
declared digital arithmetic, not analog/ADC exactness.

## Executed operator and complete-decoder gates

Both axes replay all 48 frozen operators and nine source policies using actual
CPU `torch._int_mm`. Every complete output fingerprint, metric, regional SSE and
source-grid identity matches the earlier same-grid spatial-retirement result.
An independent wide-integer oracle covers all 16 support masks, signs, tails,
both axes, cache reuse and multiple N panels. No reference product selects a
runtime decision.

The complete 128px decoder uses one existing central 4x4 latent crop. All 24
previously studied dense 3x3 layers are modified, covering 99.9014% of recorded
dense-3x3 MACs, not total network computation or energy. Two native repetitions
match the historical output. Each packed/reference pair asserts identical final
uint32 words, all 24 layer inputs/outputs and all 641 current grid records.

| Source policy | Modeled returns, row / column | Pixel PSNR vs native, row / column (dB) |
|---|---:|---:|
| Unpacked reference for every listed policy | 892,928 / 892,928 | Same as its paired packed result |
| Fixed isolated index 1 | 794,496 / 794,496 | 49.87390 / 49.28249 |
| Current largest-range isolation | 808,151 / 829,075 | 49.49808 / 49.45898 |
| Full / isolate / independent, R4 | 794,476 / 794,479 | 49.54994 / 48.75645 |
| Full sharing | 794,368 / 794,368 | 48.39731 / 48.04831 |

Fixed index 1 reduces returns by 11.02% with no additional numerical error
relative to that selected quantized grid. Quantization error versus native
remains. This is one cropped reconstruction, not FID or population/task quality.
CPU duration is not target accelerator latency.

Narrow, late C128 layers account for about 40.3% of dense F2 issue geometry
despite about 25% of dense-3x3 MACs. Uniform frozen samples give only 3.23%
fixed-index return savings; using that percentage as a complete-decoder estimate
would miss spatial weighting. Earlier twelve-layer scopes omitted these layers.

## Paid operands, state and bounded weight reuse

The independent header auditor checks hashes, complete nonduplicated
case/layer/region/K/N/column coverage, current grid identities, closed-form
admission and native cohort context counts. A missing all-zero region fails even
when it would leave aggregate issue totals unchanged. It imports no decoder,
quantizer, packet compiler or product provider.

For fixed index 1, the complete decode changes the following counters identically
on both axes. Values are modeled events derived from actual executed dispatches.

| Counter | Unpacked | Packed |
|---|---:|---:|
| Valid MAC slots | 22,802,333,696 | 24,413,470,720 |
| Padding MAC slots | 6,457,131,008 | 1,620,574,208 |
| Valid LHS bytes | 178,143,232 | 190,730,240 |
| Fixed FP32 return-interface bytes | 457,179,136 | 406,781,952 |
| Weight contexts at the recorded 64-row cohort | 14,288 | 12,720 |

Valid slots can still contain zero-valued operands. Their energy and the energy
of gated padding slots are unknown. Fewer issues do not imply fewer active MACs.
The scale/spatial work is unchanged. Raw prefix updates save 50,397,184 scalar
state events, equivalent to 201,588,736 bytes if each event accesses FP32 SRAM.
Register-resident state has different costs. Return-interface and state-write
costs must not count the same write twice.

For one dense C128/N128 column, let M be rows sharing a loaded weight context.
At one byte per activation/weight code, the change in valid operand plus fixed
return bytes per row is `128 + 16,384 / M - 512`. It is positive at M32 and
negative at M64. This is an equal-byte-price proxy, not an energy estimate.
Across the complete recorded decode, fixed-index deltas are:

| Hypothetical cohort rows | Valid operand + return-byte change |
|---:|---:|
| 16 | +62,984,192 |
| 32 | +12,652,544 |
| 64, recorded dispatch cohort | -12,513,280 |
| 128 | -25,096,192 |
| 256 | -31,387,648 |
| 512 | -34,533,376 |

Other cohort sizes reschedule independent recorded rows; they are not native
hardware measurements. Resident-cache upper bounds at M512 exceed an example
2 MiB argument budget in 17 of 135 K/N stripes. A global M512 schedule therefore
does not follow from these counts. Streaming contexts can reduce capacity while
changing traffic; independently optimized baseline loop orders remain necessary.

Current largest-range isolation increases weight-context diversity. At M64 its
operand/return-byte delta is +64,476,032 for row and +111,751,040 for column,
despite fewer returns. This weak result is retained. The source outlier alone
does not account for receiver and weight-context cost.

The byte model assumes a proposed direct gather into packed lanes. Materializing
the additional multi-segment inputs instead costs another 100,696,064 read/write
bytes for fixed index 1, before general row-compaction/control costs. This can
erase the operand/return benefit. The CPU implementation materializes inputs;
its correctness does not make the hardware gather free.

## Stronger controls and interpretation

For the dense C128 column, valid MAC work rises by `C N`, while padding work
falls by `3 C N`. With unknown per-slot energies `e_valid` and `e_padding`, the
MAC-energy difference is `C N (e_valid - 3 e_padding)`. Strong padding gating can
make packing worse. The threshold is conditional, not a measured energy ratio.
Unchanged FP32 scale demand can also hide all array issue-cycle savings behind
a narrower postprocessing pipeline. Memory ports and dependencies remain open.

Known one-axis filtering, partial fusion and common-subexpression reuse are
required controls. BF16 F4 uses 36 vectors per C128 4x4 output region versus
48 for this packed INT8 F2 path. This method does not beat that vector count;
arithmetic, weight payload, transforms and accuracy need matched comparison.
Existing [NVDLA Winograd pipelines](https://nvdla.org/hw/v1/ias/unit_description.html#winograd-convolution)
already include input/output transforms and accumulation. Such integration
alone is not a novelty claim.

The useful outcome is an executed, exact-boundary component and a concrete
receiver-aware tradeoff. The best current static policy remains essential.
Neither a principal PhD contribution nor target energy gain is established.

## Preserved evidence and reproduction

[Sixteen losslessly archived payloads](statistics/2026-12-08-packed-inverse)
retain both source screens, both native operator campaigns, the full scope,
both complete decoder campaigns/current headers, both traffic audits and
17 resource records. The prototype source screen's redundant top-level sign
counter was unused zero; corrected rerun and original nested counters are kept.
The first traffic audit is preserved alongside the strengthened coverage audit.

Relevant entry points are `screen_packed_inverse_sources.py`,
`probe_packed_inverse_receiver.py`, `sana_frozen_decoder_scope.py`,
`probe_cpu_sana_axis_sharing.py` and `packed_inverse_traffic.py` in `scripts/`.
Each accepts `--help`; evidence records exact executed Git revisions and source
hashes. Restore archived reports/header paths before rerunning dependent CLIs.
Model/input prerequisites remain the existing pinned local assets; no new model,
capture or output-array archive is introduced.

The scoped regression passes 775 tests, with two existing dependency warnings.
Recorded model/replay jobs use 3 GiB/no-swap/2-CPU limits and a live host-space
guard. Peak charged memory is 2,787,373,056 bytes; recorded OOM counters are zero.
One path-only test-wrapper invocation failed before testing and was corrected;
its resource record remains in the archive.
