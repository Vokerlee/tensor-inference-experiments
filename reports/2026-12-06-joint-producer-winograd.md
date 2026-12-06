# Producer Winograd: exact composition and shape-dependent memory gains

The bounded integer producer now connects to actual INT8/INT32 products,
row-paired FP32 reconstruction and the six-plane inverse. All old numerical
leaves match. Under the same local-memory limits, its narrower source can free
space for larger cohorts or more retained weights. This competes with extra
digit products, alignment and source preparation; no physical energy gain is
established.

## Executed composed path

An authoritative pixel128 grid is encoded once. For one output panel, K group
and transform coordinate, the producer emits each row's low digit then high
digit. Every present digit executes a CPU INT8 K256/N128 product. The weight
context serves all spatial rows before changing. FP32 radix reconstruction
precedes source power-of-two scaling and then prepared W8 scaling. The online
inverse consumes each scaled result immediately.

All 48 old SANA cases pass, covering two existing captures and 24 layers:
4320 integer/scaled leaves and 4,521,984 final FP32 words match the old
[column-scatter receiver](2026-12-05-producer-stripe-receiver.md). Source code/
exponent fingerprints match the [stream proof](2026-12-06-producer-coordinate-stream.md).
This is frozen-operator validation, not new generated-image quality or identity
with the original late inverse.

Actual issued work is 221,824 low and 128,489 high vectors: 350,313 products,
versus 221,824 actual vectors for matched raw post8 controls. The 1.58 ratio is
specific to these patches. No extra matmul selects a format. Offline integer
fingerprints reuse computed dots. The full-layer planner instead uses a
conservative zero-to-two digit bound.

For M windows and N128, result reservation is
`6*M*128*4 + 512 + 512 + 4096` bytes: six planes, paired register, retired vector
and control. At M=64, the collector is 196,608 B, plus 512 B each for paired and
retired vectors. Additional source-side reservations include 2M-byte common
headers, 2M-byte async exponent history, ceil(M/4)-byte masks, up to 1024 B
transform scratch, 512 B digits and 256 B padded LHS staging. Source ownership,
weights/scales and expansion staging also remain charged. Async queue payloads
do not prove service throughput.

## Same arenas and strong raw controls

The new 384 profiles cover eight captured full-layer shapes, both source/loop
orders, three weight layouts, two source-padding alternatives and both im2col
placements. Each uses the shared 2 MiB argument and 2 MiB result arenas of the
[strong raw schedules](2026-12-06-joint-raw-schedules.md), with MRU slot replay
and MIN checks. Buffers/metadata are reserved before pruning. An independent
audit checks all 732 saved frontier points.

Examples use retained source, cohort-first order, padded weights, MRU and im2col
outside arguments. Within each family, minimize context actions, then source
bytes, then backing weight bytes. These selections are not energy optima.

| H×W, C→O | Raw column cohorts | Raw stream cohorts | Producer cohorts | Raw / producer context actions |
|---|---:|---:|---:|---:|
|32×32, 32→1024|1|1|1|128 /128|
|64×64, 1024→1024|6|6|3|3072 /1536|
|128×128, 1024→512|24|20|10|5120 /2560|
|256×256, 512→512|48|39|25|4992 /3200|
|512×512, 512→256|190|152|100|9728 /6400|
|512×512, 256→256|110|100|100|3200 /3200|
|1024×1024, 256→128|432|399|399|6384 /6384|
|1024×1024, 128→128|399|399|399|6384 /6384|

At 512px C256→256, the selected raw stream fetches weights 1562 times; producer
storage retains all 32 contexts and fetches them 32 times at the same 3200
programming actions. The raw frontier also has a 32-fetch plan with a smaller
cohort and 4992 programming actions. Compare both: 1562 raw fetches are not
unavoidable. Retained weights reduce backing fetches, not every programming
operation. At 1024px C128/C256, the raw stream already retains all 16 contexts;
no additional context reduction appears.

## Preparation and padding can reverse the result

For 1024px C128→128, the selected raw source store plus cohort reads totals
557,162,496 logical bytes. Fused encoded arrival gives 282,934,080 B; a separate
BF16-read/encoded-write prepass gives 819,804,992 B. The prepass loses on this
source-only inventory before quantizer cost. Fused arrival needs compatible
producer order, consumers and encoder. Direct producer/consumer bypass is
another strong control: these backing stores are conditional scenarios.

C32 is an unfavorable padding case. Keeping numerical pixel128 padding uses
133,120 B of cohort source reads versus 65,536 B for compact raw BF16. Explicit
compact-live packing lowers encoded reads to 34,816 B, but requires a writer/
address/zero-supply contract. Header bytes are included. A narrower datatype
alone does not guarantee less stored data.

Header acquisition examines 16K source codes per window/K group because current
headers do not identify empty cells. Coordinate rematerialization uses 48 integer
additions and 64 aligned source value uses per window/channel, plus OR/CTZ and
digit splitting. Output panels repeat these operations under the declared loop;
no unallocated all-K header or transformed-tensor cache is credited. Raw column
preparation uses 32 FP32 additions; raw streaming uses 48. Arithmetic widths,
metadata broadcasts and actual bank transactions need separate prices.

Both digit products retain their 256-byte LHS and 512-byte FP32 output capacity.
The physical output interface is unchanged. Nor do local arenas establish
64 MiB graph residency: even the whole encoded 1024px C128 source exceeds that
capacity. Serving cohort requests needs a valid backing/streaming lifetime plan.

## Evidence and interpretation

[Complete 1.17 MB evidence](statistics/2026-12-06-joint-producer-winograd/README.md)
preserves four reports, every frontier/leaf, commands, logs and selection script.
Twenty-nine combined tests pass: independent INT64 dots, old output bits, source
replay and rejection of missing metadata or understated digit work. The schedule
auditor imports neither enumerator nor cache miss formulas. It checks reported
points, not completeness over all possible schedules.

Known [sparse Winograd matching](https://doi.org/10.1007/s11227-026-08759-0) and
[fused tensor-core Winograd](https://doi.org/10.1007/s44443-025-00452-1) are relevant
comparators. Their routing and GPU fusion do not supply this target's bank
schedule or a new live quantization policy. The present result supports joint
source/weight/result reasoning; it establishes neither a new Winograd principle
nor physical energy savings. Preserve unfavorable padding, prepass, extra-product
and already-resident-weight cases alongside gains.
