# Current-product service, finite queues and the limited zero-update opportunity

Current decoder headers now supply an explicit vector-service comparison for
packed complex Winograd. The update model preserves all three ordinary real
product returns, their prefix lifetimes and ordered K accumulation. A separate
complete-case demand ledger includes the inverse and conversion work. These are
conditional resource models, not ASIC cycle counts or energy measurements.

A support-only gating screen also found a useful negative result: although five
layers each have30.56% provably zero state updates, those updates account for
only5.90% of all recorded coordinate updates. This simple gate alone is a weak
primary optimization on the measured scope.

## Service contract

The producer offers one descriptor per abstract slot in the recorded group,
orbit, real-product and region order. A nonzero product uses a fixed128-FP32
return; a skipped product is represented by an explicit synthesized-zero event.
Both still pay the current dense state-update graph. This front end does not
compact zero descriptors away or infer extra array throughput from them.

For a real coordinate, a packet loads prior state, widens if required, applies
source and weight scales, adds in FP32, narrows if required, and stores. For a
complex pair, the first packet retains A; the second retains B and forms A-B;
the third forms C-A-B. Every product remains separately returned. Existing native
integer arithmetic supplies the numerical contract; the service witness does
not implement arithmetic values or rerun inference.

A prefix arena holds two128-scalar planes per region. Its ownership tags prevent
another orbit overwriting A/B before their consumers read them. Per-coordinate
locks and K-version tags prevent lost or reordered recurrent updates. The
oldest-ready scheduler executes at most one dependent stage per packet per
slot. Independent1R1W ports permit same-slot forwarding of prefixes, state and
tags. Unit arithmetic-stage latency and the declared capacities are assumptions,
not reverse engineering of an unspecified VPU.

The queue reserves512 bytes per incoming packet, another512 bytes for an
in-flight loaded-state vector, and64 descriptor bytes. Prefix storage reserves
2R×512 bytes. State payload and initial writes are separate; initialization
completes before offering products. These named reservations exclude exact tag
widths, scale-delivery ports, range-admission logic and physical bank layout.

## Complete-case work demand

The [existing128px decoder scope](2026-12-08-packed-complex-state.md) reuses one
central4x4 latent crop and24 modified ordinary3x3 layers; it is not population
or task-quality validation. Each
case's own current headers and native counters are audited; inherited quality
belongs to those already executed numerical policies. No network is run again.

Under a declared128-lane issue model, ideal globally packed resource demand per
one array-vector interval is:

| Current path | Multiply/add pool | Pool also charging inverse copy/sign | Separate conversions |
|---|---:|---:|---:|
| Packed complex FP32 | 5.8973 | 6.6868 | 0 |
| Packed complex FP16/BF16 | 5.8973 | 6.6868 | 2.3636 |
| Quadratic49 FP16 / column | 6.1944 | 7.0175 | 3.1257 |

The first column corresponds to the earlier preliminary bound. The second
additionally charges the executed inverse copies/signs as issues in the same
pool; it is a different mapping assumption. Dedicated wiring, move units or
common-subexpression elimination can change that mapping. Neither column is
an optimal-algorithm lower bound or a real VPU throughput specification.

For packed state, the actual scalar counts are140,451,840 scale multiplies,
70,225,920 state additions,58,521,600 integer recombination additions,
226,652,160 inverse additions,64,757,760 inverse copies and1,618,944 signs.
The16-bit state adds198,733,824 conversions including inverse loads.
Global packing and perfect overlap make the aggregate bounds optimistic.
Source transforms, quantization/statistics, initialization, metadata/scale
ports, spatial stores and physical energy remain additional.

## Finite scheduling witnesses

Three current FP16 header records represent a one-region input layer, a
16-region/four-K-group cohort, and a four-region/four-K-group cohort with the
largest zero fraction. Seventy-two scenarios vary arithmetic capacity1/2/4/8,
conversion sharing versus a separate one-vector converter, and queue1/8/32.
All real issues, dense updates, conversion counts and state accesses match
independent closed-form work. The sample support masks and header identities
are preserved in the capsule.

The16-region sample has2,944 logical packet opportunities and1,984 physical
returns. With a32-packet queue:

| Arithmetic vectors/slot | Conversion placement | Coordinate schedule slots | Descriptor backpressure slots |
|---|---|---:|---:|
| 1 | Shared arithmetic pool | 13,443 | 10,307 |
| 1 | Separate1-vector converter | 8,837 | 5,767 |
| 4 | Shared arithmetic pool | 3,372 | 380 |
| 4 | Separate1-vector converter | 4,611 | 1,603 |
| 8 | Shared arithmetic pool | 2,961 | 0 |

These update-only schedules exclude576 initialization slots and the separate
inverse. A one-packet queue needs21,249 update slots for this sample even with
many arithmetic units: its declared dependent stages cannot overlap. Larger
queues require their recorded storage and registers.

A separate converter is not automatically faster: its one-vector capacity can
become a bottleneck while a wider shared pool can issue several conversions.
Those rows have different resource totals, so they are not an area-matched
comparison or evidence that sharing is intrinsically superior.

The inverse is represented only by separate optimistic operation/read resource
bounds. Its finite dependency graph, local register-file ports and spatial
stores are not scheduled. Consequently initialization, update schedules and
inverse bounds must not be added and presented as measured whole-layer latency.

## Numerical stage-order check

The scheduled stages were also executed numerically against an independent
serial Torch recurrence. Six format/resource combinations cover FP32, FP16,
BF16, shared/separate conversion, three K groups, missing real products and
half underflow. Final words match exactly, including signed zeros. Incoming
raw returns are already integer-valued FP32; their bounded recombination needs
no uncharged integer-to-float conversion. The check validates this update
schedule's ordering and arithmetic contract, not physical pipeline latency or
an implemented inverse schedule.

## Support-proven zero updates

For independently returned products A, B and C, the real component A-B is
provably zero when A/B are absent; the imaginary component C-A-B is provably
zero when all three are absent. Absence comes from existing source-code and
prepared-weight support. Cancellation of nonzero products is not inferred.
No extra matrix product or observer is used.

Across all24 layers,4,145,152 of70,225,920 scalar state updates meet this
sufficient proof:5.9026%. The same proof hash appears for all three packed
current numerical controls. Five calls named `up_blocks.*.0.conv` each
have30.5556% proved zeros; all remaining calls have none under this proof.
The maximum within this set is8,290,304 avoided scale multiplies and16,580,608
FP16 payload read/write bytes. Initial writes and inverse accesses remain.
This is not a recorded saving or total-energy estimate.

The receiver still executes every update. A future gate must handle signed
zero: skipping an additive zero can change FP16/FP32 words after underflow.
Lazy initialization, zero metadata, ports and complete numerical propagation
also require validation. Matching flags across these controls do not establish
whether they depend on the input or are structurally determined; static
producer/shape analysis remains a strong comparator.

## Strong prior hardware and evidence

[Andri et al.](https://arxiv.org/html/2209.12982v1), SectionsIV-B2 andV-B3,
already size dedicated output transforms against matrix-producer bandwidth.
Therefore a general-VPU bottleneck does not prove an unavoidable Winograd cost
or a new transform-engine contribution.
[NVDLA](https://nvdla.org/hw/v1/ias/unit_description.html) already performs
Winograd post-additions in CMAC before forwarding spatial partials to CACC.
These are required placement alternatives, with their own arithmetic, memory
and producer interfaces; their timing must not be transferred to another system.

[The lossless capsule](statistics/2026-12-08-coherent-service) preserves complete
resource demands, all72 finite witnesses, every layer's zero-update opportunity
and bounded host resources. The1,104-test scoped regression passes with two
existing dependency warnings. A [numerical-stage supplement](statistics/2026-12-08-coherent-service-arithmetic)
preserves43 targeted tests, including the six new numerical cases. Jobs use3GiB
maximum,2.5GiB memory-high, no swap,
two CPUs and a live host-space guard; recorded limit events are zero. No model,
activation, image or output-array archive is added.

`coherent_update_service.py` supplies the finite update witness;
`profile_coherent_service.py` reads audited current capsules and keeps inverse
bounds separate. `coherent_zero_components.py` implements the sufficient proof;
`profile_coherent_zero_updates.py` measures it over complete current headers.
The profiler inputs are the existing packed-state capsule. New service capacity
choices are numerical resource assumptions, not ISA features or chip measurements.
