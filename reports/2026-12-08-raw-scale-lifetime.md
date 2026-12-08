# Reusing raw-result storage for live scales

One raw integer plane plus one typed raw/scale plane replaces the earlier two
raw-prefix planes. Native INT8 execution preserves the matched quantized output
exactly on both axes, including complete cropped decoder forwards. The main
state remains six planes. A separate dense finite-queue model removes the earlier
double-read conflict under its stated resources; it also exposes a VPU bottleneck.
Neither result measures target energy or establishes a new PhD contribution.

## The lifetime change

For a fixed-isolate1 F2 inverse column, write its ordinary integer coordinate
products as `P0, P1, P2, P3`. Coordinate 1 uses its own live source and prepared
weight scales. Coordinates 0, 2 and 3 share source scale alpha and weight scale
beta, with the same FP32 association as the matched receiver.

When all three remaining coordinates are structurally live, one raw plane R
supports the following sequence:

| Arrival | Raw-plane action | Fixed FP32 transfer |
|---|---|---|
| P0 | Store P0 | None |
| P1, if live | No raw access | Isolated P1 |
| P2 | Read P0; replace it with -P2 | A = P0 + P2, through bypass |
| P3 | Read -P2; release the row | B = -P2 - P3, through bypass |

The consumer forms sigma = alpha * beta once at A, forwards it from N-element
scratch, stores it in its cache row, and scales A. At B it reads that same
scale and scales B. A and B affect different spatial output rows; each row's
column/K order and the earlier isolated contribution remain unchanged.
Failed sigma formation retains the earlier sequential scaling fallback.

If fewer than three remaining coordinates are live, aggregation cannot reduce
the already zero-gated transfer count. Those rows forward ordinary products.
The same consumer cache row then holds a pending P0 or P2 until the remaining
role is ready. A single P2 transfer can serve opposite-sign roles. A lone P0
waits until after the isolated phase, preserving FP32 accumulation order.
Admission uses operand-code support, never observed output cancellation.

The main payload is four FP32 spatial planes, one INT32 raw plane and one FP32
typed cache: 24MN bytes, matching the earlier six-plane reference. Reported row
scratch is 20N bytes: an integer packet, FP32 wire, two consumer role vectors and
one scale vector. Metadata, coefficient copies and numerical product-batch
workspace are separate. Main-state equality does not imply identical total
scratch or a physical bank allocation.

## Numerical and independent accounting gates

All 16 support masks, multiple K groups, output widths 1/7/128, signed zero,
underflow and overflow-scale/zero-product cases preserve reference words and
scale/spatial work. Native tests additionally cover both axes, K/N tails and
zero weight panels. All 48 frozen operators on each axis retain historical
output fingerprints, metrics, regional SSE and current grids.

Complete 128px forwards reuse the existing central 4x4 latent crop and all 24
selected dense 3x3 layers, covering 99.9014% of recorded dense-3x3 MACs only.
Two native repeats reproduce their reference. On both axes, the new/reference
pair asserts identical final uint32 words, all 24 layer trajectories and all
641 current source-grid records. PSNR remains 50.30473 dB for row and 49.87780 dB
for column; this is one cropped reconstruction, not population quality or FID.

| Matched implementation | Array vectors | Fixed FP32 returns |
|---|---:|---:|
| Ordinary coordinates | 892,928 | 892,928 |
| Earlier paired local aggregate | 892,928 | 696,192 |
| One-raw/typed-scale lifetime | 892,928 | 696,192 |

The return saving remains 100,728,832 bytes, or 22.03%; there is no additional
MAC or array-issue reduction. Historical ordinary/paired call counters,
identities, quality and error tails replay unchanged. An independent header
audit checks complete region/K/N coverage, both main/cache sizes, scale work,
ordinary products and raw/cache arithmetic and memory events.

For a dense eligible row, the earlier paired materialization has eight raw
word events: four writes, two update reads and two return reads. The bypass
version has four raw events plus one scale write/read pair: six events.
This 25% reduction concerns that declared dense state-access model. It excludes
coefficient/spatial traffic, metadata, queues and other stronger fused/bypass
baselines; it is not a measured SRAM or whole-device energy reduction.

## Finite FIFO and vector-service witnesses

The separate service model checks 81 dense scenarios with per-row ownership,
one raw read/write, independent scale-cache ports, one return transfer and at
most one consumer packet completion per abstract tick. Local add/sign units and
immediate read/modify/write forwarding are explicit assumptions. FIFO packets
cost 512 bytes each; consume-before-enqueue introduces one tick minimum latency.
SRAM latency, actual physical banking, MAC fill, weight setup and sparse phases
are outside this model.

For M=64 and 16 columns, 4,096 array vectors produce 3,072 returns and need
5,120 vector multiplies, the same scaling work as the matched baseline:

| Multiply capacity per tick | FIFO slots | Abstract ticks | Backpressure ticks |
|---|---:|---:|---:|
| 1 | 1 | 6,145 | 2,048 |
| 1 | 16 | 5,920 | 1,808 |
| 2 | 1 | 4,097 | 0 |
| 4 | 1 | 4,097 | 0 |

Thus a dense 1R1W witness exists with the declared forwarding and adequate
multiply capacity, rather than a free two-read bank. More queue memory does not
remove a slow VPU. Two service slots per tick are not a claim that two dependent
real multiplications complete in one hardware clock; actual pipelines and
latencies still require specification. These are service witnesses, neither
chip timings nor speedups over a fully scheduled baseline.

## Is input-aware support dispatch justified here?

An independent audit pairs the two historical frozen captures for each of the
24 layers. Per axis, all 38,912 source-support bits and 34,560 panel/column/row
eligibility decisions agree across inputs. Integer codes and live scale hashes
change in all 38 paired K groups, so this is not identical input data.

These pairs provide no observed benefit from choosing a lowering dynamically
from Boolean support instead of a static shape/context choice. They do not prove
support is universally static, and do not invalidate dynamic range/scaling.
Any subsequent input-aware selector must beat that stronger static control and
pay observation, decision and switching costs.

The return interface is also only one energy component. With return fraction f
and zero added cost, the existing optimistic whole-energy ceiling is 0.220327f;
f=5% gives at most 1.10%. A scale-cache optimization adds its own conditional
local-memory term, not permission to count all datapath energy as return energy.
Digital aggregation after an ADC leaves the ordinary conversions unchanged.

## Evidence and reproduction

[Thirteen lossless statistical payloads](statistics/2026-12-08-raw-scale-lifetime)
retain current replays, headers, independent counts, service/support audits,
historical comparisons and resource records. No new models or tensor archives
are added. Runs use the existing pinned dependencies and local inputs, with
3 GiB/no-swap/2-CPU and live host-space guards.

`probe_pre_return_receiver.py --layout raw-scale` selects the frozen replay.
The complete driver accepts `isolated-weight-fixed1`, then either or both
`pre-return-isolated-weight-fixed1` and `raw-scale-isolated-weight-fixed1`.
`audit_local_return_headers.py`, `raw_scale_service.py` and
`audit_support_variation.py` reproduce their respective statistical checks.
Restore archived original paths when a dependent command needs them.
