# Narrow Winograd coordinate state with an explicit column inverse

Current INT8 quadratic F4 now retains coordinate sums in actual FP16 or BF16
backing, while every update still adds in FP32. An explicit separable inverse
widens one coordinate column at a time. On the existing complete cropped decoder,
FP16 remains close to the original FP32-state quality and avoids the large
workspace of a full-array widening control. Placement of the state codec can
nevertheless reverse the selected memory-traffic benefit.

This is a fixed-format numerical/storage control combined with current activation
scales, not a new adaptive state-format algorithm. Source/weight coding, matrix
geometry and fixed FP32 array returns are unchanged.

## Arithmetic and actual backing

For each coordinate and K256 contribution, the receiver loads its prior state
into FP32, adds the scaled native INT8 product in FP32, then stores using the
selected format. FP16 uses IEEE nearest-even conversion; BF16 uses nearest-even
bit rounding and a uint16 backing array. BF16 is not represented by a FP32 array
with a hypothetical two-byte counter. Nonfinite updates or rounded-store overflow
are rejected; no free retry, clipping or wide fallback is credited.

The original FP32/library-inverse path remains the default. Additional controls
separate storage format from inverse arithmetic: FP32/column, FP16/full-widening,
FP16/column and BF16/column. The column inverse uses the known0/±1 coefficients:
load seven coordinates, widen them, form four vertical values, then perform the
horizontal transformation. Its fixed nonzero add order can differ from a
library matrix product. It requires no additional receiving matrix product or
per-network activation calibration.

Let R denote common4x4 output regions and N the valid output-panel width, at most
128. The49 coordinate planes occupy196RN bytes in FP32 or98RN bytes in a16-bit
format. Their update scratch and BF16 rounding scratch are separate. One widened
column occupies28RN bytes; retained vertical results occupy112RN bytes. That
column is released before allocating the64RN-byte spatial result.

At R16/N128, peak owned internal coordinate/update/inverse arrays are:

| State and inverse | Peak owned internal bytes |
|---|---:|
| FP32 / column | 770,048 |
| FP16 / full widening | 970,752 |
| FP16 / column | 569,344 |
| BF16 / column | 577,536 |

FP16/column reduces this inventory26.06% relative to FP32/column and41.35%
relative to the full-widening FP16 control. These figures exclude the caller's
complete output, source encoding, prepared weights, native product workspaces
and library internals. They are actual named-array inventories, not process RSS,
a physical SRAM allocation, a bank schedule or total-chip memory.

## Numerical gates

Independent Torch dtype conversions verify FP32-add/rounded-store recurrence,
including ties, underflow, signed zero, finite FP16 boundary values and rejected
overflow. Wide INT64 coordinate products check native K/N tails and recurrent
rounding. Independent small-integer convolution/inverse tests verify the fixed
add graph, while floating comparisons use an explicit magnitude-based rounding
bound rather than assuming bit identity.

All48 frozen operators reproduce the earlier FP32 and FP16/full-widening output
words, metrics, regional SSE and matrix work exactly. Aggregate reference SSE is
45,644,458.916 for original FP32 state and45,642,827.946 for FP16/full widening.
The extra storage-change SSE is0.0140% of the original quantization SSE; this
is a squared-error ratio, not an amplitude ratio. Only13 of48 operator SSEs
improve. The unfavorable cases are retained, and slight cancellation is not a
universal accuracy guarantee. BF16 storage is less accurate in this screen.

The complete128px decoder reuses the central4x4 latent crop and all24 selected
dense3x3 layers:99.9014% of recorded dense3x3 MACs only. Two native repeats match
the saved reference. Every policy receives its own current propagated inputs.

| Quadratic F4 coordinate state / inverse | Image PSNR, dB | Raw maximum error | Array / fixed-return vectors |
|---|---:|---:|---:|
| FP32 / library | 49.6809 | 0.0625 | 676,104 |
| FP32 / column | 49.6730 | 0.060546875 | 676,104 |
| FP16 / full widening | 49.6645 | 0.06640625 | 676,104 |
| FP16 / column | 49.6645 | 0.06640625 | 676,104 |
| BF16 / column | 49.0584 | 0.09521484375 | 676,104 |

The two FP16 inverses have identical final words, all24 layer input/output
trajectories and complete current source headers in this run. This does not
make their local FP32 inverses universally bit identical. The previous FP32
and local-F2 controls still reproduce their historical complete records exactly.
One cropped reconstruction is not task acceptance, FID or population quality.

## Codec placement changes the byte result

The array continues returning128 FP32 values per issued vector. The measured
coordinate read/write inventory is1,081,995,264 logical bytes for FP32/column
and540,997,632 for either16-bit state. The latter additionally performs
270,498,816 scalar conversions across updates and final inverse loads.
Initial zero-state payload writes add317,313,024 bytes for FP32 and158,656,512
for16-bit state. The placement table includes those initial writes. Physical
line packing, converter throughput and bank service are not measured.

Three explicit placements give different selected-interface counts:

| Placement | FP32 state, bytes | FP16 state, bytes |
|---|---:|---:|
| Inline codec; raw return bypasses SRAM | 1,399,308,288 | 699,654,144 |
| Raw FP32 result written/read once before state update | 2,091,638,784 | 1,391,984,640 |
| Additional FP32 updated-state write/read before encoding | 2,091,638,784 | 2,156,666,880 |

Thus retained-state bytes halve, while raw-staged bytes fall33.45%. Placing the
codec after an additional FP32 state store instead increases this selected byte
count3.11%. These are conditional interface ledgers, not total SRAM/NoC or
whole-energy results: inverse/spatial, operand/cache, metadata and source traffic
are additional. All software coordinate updates, including known-zero rows,
are counted; no unimplemented zero-pruned epilogue is credited.

At the common executed R16 cohort, matrix work and weight programming do not
fall. The earlier approximately15% programming opportunity came from a hypothetical
capacity change. It must be reevaluated with these real lifetimes, conversion
placement and feasible larger cohorts before being called a hardware saving.

## Prior work and evidence

Compressed recurrent state and its effect on tiling/reloads are already explicit
in [HBQ](https://arxiv.org/html/2609.00450v1), including live MXINT8 PSUM storage.
[APSQ](https://arxiv.org/html/2505.03748v1) combines rounded accumulation, grouping
and dedicated hardware. Neither fixed FP16 storage nor adding a Winograd label
establishes novelty. The present controls supply a concrete quality/cost baseline
for a specified future autonomous policy and its hardware placement.

[The lossless capsule](statistics/2026-12-08-coordinate-state) preserves all frozen
and complete results, current headers, independent storage/conversion accounting,
both placement summaries, the exploratory statistic reference and bounded host
resources. The [initialization supplement](statistics/2026-12-08-coordinate-initialization)
adds initial payload writes to the final placement ledger; the earlier read/write-
only summaries remain preserved. A first-update bypass would be a different
implementation and is not credited here. No models or output-array archives are added. The998-test scoped
regression passes with two existing dependency warnings. Jobs use3GiB maximum,
2.5GiB memory-high, no swap, two CPUs and a live host-space guard; recorded memory
limit events are zero.

`CoordinateState` and `coordinate_column_inverse.py` provide the explicit backing
and inverse. `f4_integer_receiver.py` accepts `state_format` and `inverse_layout`;
its default remains FP32/library. `probe_narrow_f4_state.py` reproduces frozen
controls and optional historical checks. The complete driver accepts the four
`quadratic-*` state controls. `audit_bf16_control_headers.py` validates their bytes,
conversion work and absence of hidden full widening; `profile_coordinate_state_cost.py`
checks the complete FP16 inverse replay and separates codec placements. Existing
pinned input/checkpoint prerequisites remain unchanged.
