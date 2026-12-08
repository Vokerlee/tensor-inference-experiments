# Local inverse aggregation: exact outputs and fewer fixed returns

Ordinary INT8 coordinate products now feed a local integer aggregation stage
and a row-wise FP32 receiver. On the existing cropped decoder, this preserves
the quantized result exactly while reducing modeled fixed returns by 22.03%.
It does not duplicate matrix products. Numerical execution and retained state
are checked; a realizable overlapped memory schedule and energy gain remain open.

## Explicit placement and arithmetic contract

For one oriented F2 inverse column let `P_i = q_i U_i` be its four coordinate
products, `i = 0, 1, 2, 3`. The fixed-isolate1 source/weight grid keeps separate
scales for coordinate 1 and common scales for coordinates 0, 2 and 3.
Its isolated contribution is scaled and scattered before the remaining roles
`A = P_0 + P_2` and `B = -P_2 - P_3`.

The local stage consumes every ordinary supported coordinate product once.
It retains two raw prefix planes and transmits the isolated product plus
completed roles. Structural zeros are omitted on both paths. If only P2
contributes to the remaining roles, one transfer serves `A = P_2` and
`B = -P_2`, with a counted signed route. No observed cancellation or result-zero
oracle removes work.

The receiver retains four spatial planes and two N-element raw row vectors,
plus one N-element combined-scale scratch vector. It forms the shared scale
once for a live pair and preserves the earlier FP32 multiplication/spatial
accumulation order, including failed combined-scale formation and fallback.
The local integer prefixes satisfy the declared digital exactness bound below
2^24. The external modeled transfers remain FP32; exact analog/ADC products
and an existing standalone integer-return ISA are not assumed.

Local two-plane state plus four spatial planes has the same six-plane payload
as the earlier inverse, with additional O(N) row scratch. The implementation
does not hide another two M-by-N receiver planes. Metadata, scratch copies,
sign actions and integer-to-FP32 transfers are counted separately. Software
product batches are numerical workspace, not a physical SRAM allocation.

This is an explicit proposed placement before the wide return boundary.
[NVDLA v1 CMAC](https://nvdla.org/hw/v1/ias/unit_description.html#convolution-mac)
already performs Winograd post-additions before forwarding spatial partials
to its accumulator. Generic internal inverse aggregation is therefore an
existing hardware comparison, rather than a new principle established here.
Its documented arithmetic and mapping do not automatically supply this
live-scale contract or a schedule for another matrix interface.

## Executed numerical gates

Independent wide-coordinate tests cover all support masks, signed reuse,
multiple K groups and normal, underflow and zero-product/overflow-scale cases.
Native CPU INT8 tests cover both orientations, channel/output tails, zero
weight panels and matched ordinary array work. Invalid phase, support, role
and scale contracts reject. The scoped regression passes 830 tests with two
existing dependency warnings.

Both orientations replay all 48 frozen operators from the two old inputs.
Every output fingerprint, metric, regional SSE and current source grid matches
the historical finer-weight receiver. Each orientation still issues 221,824
ordinary array vectors while emitting 183,936 modeled fixed returns. No new
matrix multiplication selects a runtime mode.

The complete 128px decoder uses the same existing central 4x4 latent crop and
24 selected dense 3x3 layers: 99.9014% of recorded dense-3x3 MACs, not total
network compute or energy. Two native repetitions match the historical output.
Both existing ordinary/packed controls replay their old per-layer counters,
metrics, error tails and final words exactly.

| Implementation, same finer-weight grid | Ordinary/packed array vectors | Fixed return vectors |
|---|---:|---:|
| Ordinary coordinate receiver | 892,928 | 892,928 |
| K-packed inverse roles | 794,496 | 794,496 |
| Ordinary products, local aggregation | 892,928 | 696,192 |

Each new local/reference pair asserts identical final uint32 words, all 24
layer inputs/outputs and all 641 current source-grid records. Pixel PSNR remains
50.30473 dB for row and 49.87780 dB for column. Existing quantization errors,
including the worse row maximum-error tradeoff, are unchanged. This is one
cropped reconstruction, not FID or population/task quality.

Local aggregation saves 100,728,832 fixed FP32 interface bytes on either
orientation. Ordinary array products and weight-context counts are unchanged;
the K-packed method instead reduces padded array issues while duplicating
some valid products. These are different resource tradeoffs.

## Coverage, storage, ports and energy limits

An independent header auditor imports no decoder, encoder, local aggregator or
product provider. It checks hashes, complete nonduplicated case/layer/region/K/N
coverage, matching current grids/weight support, signed aliases, actual return
counts and the six-plane-plus-row-scratch sizes. It rejects missing zero-work
regions, duplicate cases/layers and invented transfer or workspace evidence.
Common scale formation/fallback and spatial work match the reference.

The current numerical implementation processes a column's ordinary products
and then drains its role rows. Under an abstract one-product/one-transfer rate
and zero local/postprocessing latency, serial product-plus-role-flush demand
is 1,357,056 units versus an ideal array/return overlap floor of 892,928.
These are service counts, not chip clocks or a demonstrated physical schedule.

For overlap, a P3 update can require a local B-prefix read/write at the same
time that an older B return needs another read. A single-read/single-write
bank cannot serve both reads simultaneously without another mechanism.
Forwarding, banking, delayed output or extra ports must be specified and paid.
Skipping zero products shortens nominal phase gaps, so a schedule based on
four unconditional M-row phases is insufficient. Pair ordering also constrains
combined-scale lifetime and scratch reuse.

Reducing output traffic does not establish a large reduction in total energy.
If the return path contributes a declared fraction `f` of baseline energy,
and each return has equal energy with zero added cost, the optimistic whole
energy saving is at most `0.220327 f`. For example:

| Assumed return-path energy share | Optimistic whole-energy saving ceiling |
|---:|---:|
| 2% | 0.44% |
| 5% | 1.10% |
| 10% | 2.20% |
| 20% | 4.41% |
| 40% | 8.81% |

Those shares are scenario parameters, not measured target values. Local SRAM,
register, routing, conversion and control costs reduce the ceiling. Internal
PE operand movement is distinct from the output interface. BF16 F4, one-axis
filtering and established fused hardware remain required stronger comparisons.
CPU duration is not target accelerator latency.

## Preserved evidence and reproduction

[Twelve lossless statistical payloads](statistics/2026-12-08-pre-return-execution)
retain the independent opportunity audit, both native-operator campaigns,
both complete decoder campaigns/current headers, independent accounting and
historical replay, and ten bounded job records. No new models, captures or
output tensor archives are added.

Entry points in `scripts/` are `audit_pre_return_roles.py`,
`probe_pre_return_receiver.py`, `probe_cpu_sana_axis_sharing.py` and
`audit_local_return_headers.py`. The complete driver accepts
`isolated-weight-fixed1`, `packed-isolated-weight-fixed1`, then
`pre-return-isolated-weight-fixed1`; both matched variants share one retained
reference and keep the original default cases unchanged. Archived reports can
be inspected directly; restore original report/header paths for dependent
commands where needed. Existing pinned model/input prerequisites are unchanged.
All recorded jobs use the 3 GiB/no-swap/2-CPU and live host-space guards, with
zero OOM events.
