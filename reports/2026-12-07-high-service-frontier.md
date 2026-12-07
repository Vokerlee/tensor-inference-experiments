# HIGH reuse after dependency, routing and temporary-storage costs

The [consecutive-source study](2026-12-07-contiguous-high-state.md) found fewer
array operations at fixed affine9 precision. Its 5.23% work reduction does not
establish a faster or more efficient implementation. The new
[evidence capsule](statistics/2026-12-07-high-service-frontier/README.md) retains
nine complete service campaigns, matched-control analysis and all regressions.
No additional model or activation capture is used.

## Three implementations, with unchanged quantized values

1. **Held arithmetic state:** one HIGH register is retained until its previous
   row's LOW/HIGH/offset join completes. Subsequent updates cannot overwrite it
   earlier. Independent direct products may be prepared ahead in the baseline.
2. **Snapshots:** changed sparse/delta results are copied into immutable FIFO
   entries. Exact repeats share a reference. This releases the arithmetic state
   earlier, but copies, state commits, row references and longer entry lifetimes
   are paid.
3. **Exact-reference sharing:** only exactly equal effective HIGH masks reuse a
   previous product. A changed mask follows the ordinary direct sparse/dense
   route. Existing direct products remain in their normal FIFO, and repeated
   rows refer to that immutable entry. There is no separate HIGH arithmetic
   register, state commit or snapshot copy. The previous product remains leased
   through the next source comparison and all its output consumers; the model
   does not use advance knowledge to release an entry early.

The third option exchanges less arithmetic reuse for a much simpler dependency
path. It still needs a source mask/polarity, row references, entry lifetime
management and suitable FIFO ports. These are reference implementations of
known reuse ideas, not a novelty claim.

## Strong direct controls matter

A limit of four sparse updates is not universally efficient. At a slower
vector unit, doing those updates can cost more than another required array
product. We therefore compare direct limits 0/1/2/4 at identical affine9 values.
Limit zero uses the array for every nonzero HIGH mask. The live differential
limit may instead be zero while direct sparse updates remain enabled: only
exact repeats are then shared.

For example, one conditional M128 scenario with vector period4 completes the
limit4 direct control in728,829 ticks and the limit4 snapshot variant in626,527.
That apparent improvement disappears against the limit0 direct control at
368,640 ticks. A weak threshold can therefore create a misleading headline.
All three outcomes are retained.

## Conditional M128 frontier

The table fixes array issue period1, array latency128, join period1 and native
source period1. Periods are abstract scenario parameters, **not target cycles**.
The shared ARG scenario permits only one array-input or sparse-weight-row read
per tick; the disjoint scenario permits both. FIFO ports are independent in
this model and must be implemented or further constrained before hardware use.

Each row contains the same960 cold, drained source contexts. The best fixed
direct threshold is chosen over all twelve selected inputs. The direct context
oracle may choose a different threshold for each context: it is an offline
comparison bound, not a free runtime controller or a globally optimal schedule.
Reference thresholds in the table are likewise selected on this development
data and require held-out validation before becoming a policy.

| Vector period | Shared ARG | Shared join/vector unit | Best fixed direct ticks | Direct context oracle | Best fixed reference limit | Reference ticks |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 1 | No | No | 312,426 | 311,318 | 4 | 303,307 |
| 1 | No | Yes | 334,070 | 325,203 | 4 | 313,053 |
| 1 | Yes | No | 368,460 | 368,458 | 1 | 338,588 |
| 1 | Yes | Yes | 368,370 | 368,368 | 1 | 338,471 |
| 4 | No | No | 361,500 | 350,371 | 2 | 329,965 |
| 4 | No | Yes | 368,640 | 357,474 | 1 | 331,527 |
| 4 | Yes | No | 368,640 | 366,748 | 1 | 338,588 |
| 4 | Yes | Yes | 368,640 | 367,806 | 1 | 338,026 |

Reference sharing reduces conditional completion ticks by2.57–8.11% even
against these per-context direct controls. It is not always the fastest live
variant: with a shared ARG port and separate fast join unit, the limit1 snapshot
variant reaches325,961 ticks, versus338,588 for reference sharing. Other snapshot
and held-register configurations regress. Retain the alternatives rather than
claiming universal dominance for one mechanism.

## Queues and energy remain decisive

For the first table row, exact-reference sharing at direct limit4 removes only
1,827 array events:182,244 to180,417. Its larger change is sparse update steps:
136,992 to88,136. This is a different mechanism balance from the earlier
differential-state result. It needs no new correction-result copies; its peak
pending payload is37,376 bytes, plus a two-byte reference reservation per row
and source history. The queue payload is still real storage, not free reuse.

Reference variants selected in the table need about12–37KiB of temporary
payload. A scenario retaining an M128×N4096 FP32 output tile already fills a
2MiB RESULT arena; separate pending products do not fit there. M64 leaves room
but changes tiling and potential weight promotions. A proposed ARG-backed
queue fits the alternative reservation, but requires an additional write/read
path and bandwidth. Neither that route nor aliasing integer pending products
with scaled FP32 output partials is assumed to exist. The latter also requires
an independent rounding/retirement proof.

The model reports materialized FIFO reads/writes and peak simultaneous demand.
It does not enforce physical SRAM-bank or output-port arbitration, price XOR
logic, validate source-controller frequency or synthesize the datapath. A source
observer running at one quarter of the baseline rate can erase the opportunity
in the retained held-register/snapshot sensitivity cases. Binary HIGH products may already have low
switching energy; treating each as an ordinary full-U8 product would overprice
the savings. No energy or complete-network speedup follows from this table.

## Verification and next gate

All source values are from the previously verified twelve native operands.
Default-limit direct and differential work matches that screen; signed-weight timed replay checks
held, snapshot and reference execution. Calendar tests check release times,
dependencies and resource non-overlap. The combined suite has172 passing tests.
The schedules remain a conditional fixed-dispatcher model, not an optimal or
cycle-accurate accelerator simulator.

[Transitive Array](https://arxiv.org/html/2504.16339v1) already constructs live
hardware reuse schedules; [MCBP](https://arxiv.org/html/2509.10372v1) already
exploits repeated bit patterns. A one-entry FIFO mechanism has to justify its
specific cost and mapping rather than claim result reuse itself as new.

The next numerical gate is exact-reference execution with actual pinned weight
tiles and all captured tokens, followed by output-port constraints and a cost
ledger against the best direct alternatives. A practical component may survive;
its end-to-end benefit and a sufficient PhD contribution remain unproven.
