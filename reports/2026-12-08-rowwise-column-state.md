# Single-row inverse workspace and finite postprocessing service

The ordered coherent F4 receiver now consumes each completed column one region
row at a time. It preserves the same typed K recurrence, source/weight encodings
and literal inverse arithmetic as the previous packed controls. The smaller
workspace admits larger cohorts in the conditional memory model. A separate
finite service witness exposes the registers and ports needed to use that
workspace; neither result establishes target energy or clocks.

## Executed storage and numerical identity

R counts common4x4 output regions; N is a valid panel width, at most128.
All K contributions to a column finish before its inverse. Each region then
reuses a view of the existing update scratch and4/8 FP32 vertical vectors.
`CoordinateState.load_row` reads and charges only that region's stored values.
The full-cohort and single-row paths share one literal inverse implementation.
No widened column or full-plane inverse load is introduced.

| Owned array | Whole-cohort vertical | Single-row vertical |
|---|---:|---:|
| Active FP16 coordinate words | 24RN | 24RN |
| Existing FP32 update/load scratch | 4RN | 4RN |
| Largest FP32 vertical workspace | 32RN | 32N |
| FP32 spatial partials | 64RN | 64RN |
| FP16 peak | 124RN | 92RN+32N |
| FP32 peak | 148RN | 116RN+32N |
| BF16 peak, including rounding scratch | 128RN | 96RN+32N |

At R16/N128, FP16 internal arrays peak at192,512 bytes, versus253,952 for the
previous column implementation and483,328 for the global packed control.
Caller output, encoded source, prepared weights and dot/scale temporaries are
separate. Tests observe actual allocation shapes, prohibit full-plane inverse
loads, check row views share the owned scratch and verify dead-column release.

Column order remains0,1,2,paired3/4,5. Global conjugacy, source-then-weight scale
order, literal repeated additions and final bias position remain unchanged.
Each region/output still pays140 inverse additions,40 copies and one sign.
State initialization still covers36 planes over successive column lifetimes;
state read/write/conversion totals and all46 INT8 forms remain paid. Proposed
INT8K256/N128 is distinct from existing FP8; every issued real product retains
its ordinary128-FP32 return.

All48 old frozen operators and all three state formats match the global packed
control in complete output identities, metrics, regional SSE and canonical
source/panel headers. Independent INT64 four-dot tests cover both pair guards,
multiple K groups and N tails. Recurrent typed-state, negative-zero and basis
checks preserve the reference words.

The same128px decoder crop and24 ordinary3x3 layers were executed with FP32,
FP16 and BF16 single-row controls. Two native repetitions match the saved
reference. All final words,24 layer input/output trajectories,591 complete
current header records per format and non-peak work match the historical global
control. PSNR remains49.455706 /49.516975 /49.051666dB respectively; all cases
issue656,880 array/return vectors. These are current propagated inputs, not
replacement reference activations.

Six existing captured operators, repeated cyclically to101 regions, also pass
54 code/scale/output checks for global packed FP16, quadratic FP16 and single-row
FP16 at cohorts7/16/94. Unsplit global/single-row identities match. Repeated
patches test geometry, not independent samples or complete new-cohort network
quality. One crop is not a semantic/FID/population benchmark. The scoped
regression passes1,266 tests with two existing warnings.

## Common-budget capacity

The previous argument/result reservations remain: source/scales/support,
weight slots, encoder/receiver spaces, fixed raw prefixes, caller copy, queues,
loaded-state registers, descriptors and conservative36-plane version tags.
Only the executed inverse workspace changes. Source encoding residency assumes
a blocked hardware producer; the host's global transformed arrays are not
claimed to fit the physical arenas.

Independent arithmetic verifies864 memory cases and2,592 LRU/MRU/MIN replays,
including maximal cohort admission and the semantic column-before-K ordering.
At2MiB per arena, padded sources and one cached weight context:

| Single-row state | Padded PE program bytes | Useful backing-fetch bytes | Largest cohort R |
|---|---:|---:|---:|
| FP32 | 360,677,376 | 291,340,288 | 82 |
| FP16 | 322,469,888 | 262,176,768 | 94 |
| BF16 | 332,529,664 | 267,714,560 | 92 |

FP16 reduces program bytes10.59% relative to the preceding column control's
360,677,376 bytes. Quality and matrix/scalar work are unchanged. These are
conditional current-context regroupings, not measured physical allocation or
new full-network execution at the larger cohort. Largest R is layer-specific;
early layers can already contain their complete region coverage.

FP16 with16 slots/MRU instead programs407,011,328 padded bytes and fetches
313,688,064 useful bytes: reserving a larger cache can shrink cohorts enough to
worsen both edges. Existing localF2 still has136,019,968 padded program bytes but
892,928 array vectors. Neither transform family wins without the remaining
costs. See [the earlier comparison](2026-12-08-typed-convolution-storage.md).

## Finite row-engine service

`column_inverse_service` builds dependency instructions for the same literal
inverse and schedules finite active rows under explicit arithmetic, conversion,
coordinate-read, spatial-read/write and vertical-register port limits. A loaded
scratch vector broadcasts to its vertical consumers; its next load waits until
all consumers finish. Targets retain their literal addition/subtraction order.

After the vertical transform, a spatial partial is read into the reused scratch,
receives one or two FP32 operations with separate rounding, then writes once.
The two complex contributions are not algebraically pre-doubled. Scheduled
arithmetic words match the reference on recurrent FP32/FP16/BF16 states, signed
zero and all36 independent real basis vectors. Trace tests independently check
per-slot resources and dependency ordering.

This explicit hardware mapping needs40 spatial reads and56 writes per region/
output, versus56/72 accesses in the host graph's logical tensor edges. The
difference is register reuse between consecutive operations, not a claim that
all removed edges previously reached SRAM. Common final readback/bias remains
additional. It retains181 arithmetic/move/sign vector operations and36 state
reads per region, plus36 conversions for narrow state. No scalar work vanishes.

An engine reserves eight128-lane FP32 vertical registers:4,096 bytes, even for
an N tail. Four/eight engines reserve16,384 /32,768 bytes. Existing row scratch
can be reused because updates and inverse execution do not overlap. The
single-row host inventory above is not a physical-register budget for a
multi-engine implementation; extra engines/ports must be charged separately.
The capacity sweep reserves eight return packets, while these finite service
witnesses use32. Their larger queues and register sets must be included in a
joint admission calculation before combining service and largest-cohort results.

Current FP16 headers select three finite shape/support witnesses. Every column
retains the existing bounded update queue, prefix ownership, K versions and
ordinary returns; updates drain before the inverse, and columns do not overlap.
For the16-region witness `up_blocks.3.0.conv`,1,984 real returns are issued:

| Row engines / arithmetic capacity | Initialization | Coordinate update | Inverse | Strict sum |
|---|---:|---:|---:|---:|
| 1 /1 | 576 | 8,876 | 5,584 | 15,036 |
| 1 /4 | 576 | 3,038 | 4,560 | 8,174 |
| 4 /4 | 576 | 3,038 | 1,395 | 5,009 |
| 8 /8, wider spatial ports | 576 | 3,038 | 870 | 4,484 |

Numbers are abstract service opportunities with unit stage latency, not chip
cycles. The preserved18 witnesses include conversion sharing and intermediate
port configurations. For a four-region witness, increasing4->8 engines at the
same other capacities leaves inverse service at378 opportunities while doubling
allocated vertical-register capacity. More arithmetic alone does not remove
dependency, row-coverage or memory-port limits.

The strict sum is an explicit non-overlapped consumer witness, not an optimal
lower bound or complete-layer time. Source transformation/observation, weight
setup, shared vector/skip users, common bias and final retirement are additional.
No stall-free array pipeline, physical energy saving or photonic throughput is
inferred from either the capacity table or this service model.

## Prior implementations and reproduction

These controls use known separable/streamed transformation principles.
[Andri et al.](https://arxiv.org/html/2209.12982v1), IV-B1/B2, discuss row/tap
engines, registers and bandwidth constraints;
[NVDLA](https://nvdla.org/hw/v1/ias/unit_description.html#convolution-mac)
provides dedicated Winograd post-additions. Lower liveness, finite scheduling
and a fixed format are not themselves a novel dynamic quantization algorithm.

[Complete statistics and hashes](statistics/2026-12-08-rowwise-column-state/README.md)
preserve full headers, independent numerical/capacity audits, retile checks,
finite witnesses and resource records. Snapshot
`snapshot/rowwise-column-state-source-2026-12-08` preserves the recorded source
history. Entry points add `--rowwise-columns` to the coherent frozen probe,
numerical audit, capacity probe and retile probe. Complete-current labels are
`coherent46-rowwise-fp32/fp16/bf16`; service uses
`profile_column_inverse_service.py --source ... --output ...`.

Jobs enforce3GiB hard memory,2.5GiB soft memory, no swap, two CPUs and a live4GiB
Windows-host free-space guard. The complete decoder touched the soft threshold;
pressure events are preserved. Hard-limit/OOM counters remain zero. No new
model, capture or output tensor archive was created. Host durations are not
target-chip measurements.
