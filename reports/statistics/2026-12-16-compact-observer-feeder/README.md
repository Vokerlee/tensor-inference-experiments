# Compact observer readiness and operand ownership

The [compact observer](../2026-12-16-compact-variance-observer)
gives a preactivation error interval for each K256 packet.
This replay uses the shift-square variant at eight observer
fraction bits and 16-bit weight variances. It processes the
captured SANA/LTX convolution tiles in native physical packet
order. It does not import candidate order from an offline
admission ranking. The controller adds a candidate interval
to the currently accepted error box and chooses INT8 only
when the resulting full-tile budget is satisfied. Wide BF16
packets add no error. The reference amplitude is supplied.
The numerical captures have four active output channels.
The service model charges 128 FP32 lanes per return.

## Scheduling model

The raw interface delivers a 512-byte BF16 packet at 256 bytes
per modeled tick. Narrow representation uses 256 bytes.
The frontend has a common ready epoch every 16 ticks, with
an additional tile-atomic Winograd preparation gate. The source
bank accesses before this publication boundary are not replayed.
A raw slot lasts from acquisition start through issue completion.
The model orders return and vector execution after a tile's
matrix issues. The direct path returns four FP32 output vectors.
Winograd returns 16 coordinate vectors before the external
inverse. They use distinct result footprints with a common
20,480-byte modeled arena. Operand budgets include reserved
cache and converter scratch besides live raw packets.

The blocking policy waits for every decision. The nonblocking
policy uses the decision only if it is ready at the earliest
wide issue. Both can retain a speculative narrow code next to
the raw value. A regeneration control avoids per-packet narrow
storage and reserves one shared 256-byte converter scratch.
It pays a 512-byte reread on the combined issue service for
each narrow selection. It chooses narrow only if its total
remaining service can fit within the wide issue duration.

The warm case supplies weight moments separately from the
accounted operand slots. Other cases charge 32 bytes for four
active descriptors or a 1,024-byte metadata-service stress
condition. They consume an independent inbound port or the
same raw ingress port. The shared cache option reserves space
for two, eight or 16 descriptors in the operand budget. It
charges a refill to the raw ingress and a per-packet metadata
copy until retirement. The comparison uses LRU and a fixed
pinned subset. The compiler-known im2col descriptor sequence
has nine entries reused across spatial sites. Winograd has
16 plane entries reused across the cohort's tiles. The
auditor checks coefficient moments for each reused entry.

For a fixed path and identical available raw-slot count,
the nonblocking modes with warm or independent metadata
never delay the exact wide schedule. Every issue starts at
the earliest wide start and completes no later, including
any regeneration. This propagates to raw slots and result
release through the ordered dependencies. The equal-byte
comparison can yield a smaller number of slots due to
speculative codes or metadata. That comparison requires
tracking the full ownership schedule.

The independent-port comparison has two completion contracts.
In the tagged contract a metadata copy that reaches an already
released packet slot is discarded. Any separately reserved
descriptor cache fill remains valid. In the holding contract
the packet slot stays reserved until both matrix use and its
metadata transfer finish. Even with an independent port, this
extra lifetime can delay later raw acquisitions. The
same-slot nonblocking guarantee applies to the tagged
contract. The replay counts both stale deliveries and
metadata-delayed releases explicitly.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49884975738)
audits 2,216,448 timed packet events in 28,512 settings of
16 matched four-tile cohorts. It verifies operand and result
peaks, metadata order and misses, exact numerical fallback, and
the equal-raw-slot dominance claim. Unavailable settings cannot
fit even one operand slot after reserving the other modeled state.

The table combines the two paths and compares nonblocking
speculative codes with all-wide execution at the same **byte**
budget. Each row uses its declared metadata contract and sweep.

| Metadata contract | Faster | Equal | Slower | Unavailable |
|---|---:|---:|---:|---:|
| Warm | 491 | 373 | 0 | 0 |
| Independent port with tagged discard | 433 | 440 | 567 | 288 |
| Independent port with slot held until arrival | 433 | 344 | 663 | 288 |
| Shared port without cache | 376 | 104 | 960 | 288 |
| Shared port and LRU | 947 | 309 | 1,624 | 2,304 |
| Shared port and pinned descriptors | 951 | 309 | 1,620 | 2,304 |

With the same number of raw slots, the independent tagged
case is faster in 506 settings and equal in 934. Reserving the
slot until metadata arrives creates 96 slower nonblocking
settings relative to the tagged version. Neither mode selects
any narrow packet in those 96 settings. The difference therefore
comes from the operand lifetime. The tagged transport still pays
the transfer. With warm metadata, the
largest im2col gain is 572 modeled ticks and the largest
Winograd gain is 232. Winograd finishes earlier than im2col
in every matched path pair in this grid, under both the
all-wide reference and the compared policies.

With 32-byte descriptors, pinning beats LRU in 639 matched
settings and beats the uncached shared transport in 972 of
2,592 feasible paired settings. It never loses to uncached
in that slice. With 1,024-byte descriptors, pinning beats
uncached in 200 of 288 settings, loses in 62 and ties in 26.
In the losing cases, the saved metadata transfers do not
overcome the raw-slot losses under the arena budget.

The [archive index](index.json) binds frozen sources, complete
per-setting results, timed witnesses and raw hosted logs, with
earlier snapshots for the base pipeline and cache experiments.
All ticks, bytes and raw lifetimes describe the specified model.
The replay is not a measurement of target bank addresses,
accelerator timing, physical energy, or whole-model accuracy.
