# Source, transform and weight storage must share the same schedule budget

A stronger raw BF16 baseline combines the verified six-plane receiver with
retained or K256-striped source, cached columns or streamed coordinates, and
explicit weight retention. The1,152 conditional inventories preserve5,367
nondominated points on nine listed count/byte axes. An independent implementation
rechecks every point and weight-slot fingerprint. This is a baseline and tradeoff
study, not a new quantizer or an energy/throughput result.

## Shared capacity and explicit loops

Every plan uses the same2MiB argument and2MiB result arenas. The argument arena
includes source pixels with real halo overlap, frontend scratch, code buffers,
scale metadata, weight codes/scales, an8-byte-per-slot directory and4096B control.
Both placements of the128KiB im2col buffer are retained. The result arena has
six FP32 planes, one512B retired output vector and4096B control. Row streaming
charges a4*M-byte source-scale FIFO until products return; its producer's single
current scale is not used as a whole-backend metadata bound.

For H by W inputs, C channels and O outputs, let G=ceil(C/256), P=O/128 and J
be the spatial cohort count. The declared cohort-first order is
`cohort, N panel, K group, transform column j, coordinate i, spatial row`.
It activates16*G*P*J weight contexts. Panel-first exchanges the first two loops.
A retained cohort survives across N panels; K stripes ordinarily require source
reload per panel. A sole K group or sole retained cohort has explicit reuse
exceptions. Each new coordinate waits for its previous products to retire;
concurrent context queues and DMA overlap are not assumed free.

Padded weights use32768B codes plus512B scales per context. Compact-expanded
weights retain only live K rows but reserve32768B expansion staging and program
the full padded array. Live programming is a separate unconfirmed ISA control.
Unequal compact K tails or N tails reject instead of borrowing an equal-size
cache theorem. Codes program the array; scale service is counted separately.

The column frontend holds4*M*K INT8 values and16*M scale bytes, with16*K bytes
of FP32 scratch. The coordinate stream holds one K-byte code vector and8*K
scratch bytes, but performs48 instead of32 transform additions and64 instead
of32 source-value reads per window/channel. These source-value reads describe
the unshared arithmetic graph, not measured SRAM transactions. Neither layout
establishes bank bandwidth or a clock rate.

## Weight retention is an established strong control

Cold, pinned and MRU caches start empty; panel-first phases reset their cache.
Known-future MIN is checked as a lower bound. On these complete equal-size cyclic
scans MRU attains the same miss count, using past touches only. This is established
scan replacement, as discussed by
[Chou and DeWitt, VLDB1985](https://www.vldb.org/conf/1985/P127.PDF).
It is not a new cache algorithm or a generally optimal sparse-execution policy.
The generic tests include an arbitrary stream where MRU is worse than MIN.

Backing fetches and array programming differ substantially. On1024px C256->128,
retained-column programming-minimizing plans use432 cohorts,6912 context actions
and5992 backing fetches. Retained-stream plans use399 cohorts,6384 context actions
but only16 backing fetches: all16 weight contexts remain resident. Programming
still occurs6384 times. A traffic estimate equating these events with backing
loads would mischaracterize this control.

## Shape-dependent tradeoffs

The table selects minimum-context retained-source/cohort-first/padded-weight
MRU plans with im2col outside arguments; source bytes break context ties.
It does not select an energy optimum.

| H x W, C -> O | Column cohorts | Stream cohorts | Column backing fetches | Stream backing fetches |
|---|---:|---:|---:|---:|
|32 x32,32 ->1024|1|1|128|128|
|64 x64,1024 ->1024|6|6|3032|3002|
|128 x128,1024 ->512|24|20|6000|5060|
|256 x256,512 ->512|48|39|6048|4914|
|512 x512,512 ->256|190|152|12160|9728|
|512 x512,256 ->256|110|100|3520|1562|
|1024 x1024,256 ->128|432|399|5992|16|
|1024 x1024,128 ->128|399|399|16|16|

Even within one policy, a smaller cohort can be preferable on one edge and worse
on another. For512px C256->256, a26x26 stream cohort uses100 cohorts,17 cache
slots,1562 backing fetches and3200 context activations. A20x22 cohort retains
all32 contexts and fetches weights32 times, but uses156 cohorts and4992 context
activations. Source-halo traffic rises from137.16 to139.76MiB. Both alternatives
remain saved; more frequent programming cannot be called free.

Loop order yields another tradeoff. On64px C1024->1024, panel-first striped
streaming uses2 spatial cohorts and1024 activations versus6 and3072 for the
retained cohort-first stream. Its source traffic rises from8.77 to66.00MiB.
This prevents claiming that the smaller local footprint is uniformly better.

Streaming's extra transform work can also erase gains. In the1024px C256->128
example it saves186.75MiB of backing weight codes and16.5MiB of array code
programming, but adds1,073,741,824 scalar transform additions and2,147,483,648
logical source-value reads versus the column graph. Physical reuse, arithmetic
width, SRAM banking and their energy prices determine which side dominates.
No assumed energy coefficient is used to turn this into a percentage saving.

## Evidence and next decision

The [complete capsule](statistics/2026-12-06-joint-raw-schedules/README.md)
preserves all points, code/scale/slot fingerprints and successful bounded
execution logs. Clean public source951ebd0a produced inventories;09ad4255
independently audited them. The48-case source-stream and online-receiver gates
are linked by hashes and coverage. They are old arithmetic proofs, not new
full-network interventions. Twenty-one affected tests pass.

Next compare producer-coded source and materialized transformed INT8 with these
controls, charging their own producer work, writes, reads, scales, digit issue
and result lifetimes. The measured producer representation has better sampled
local error but more matrix vectors; neither fact alone establishes an energy
benefit. Global64MiB graph residency, bank service, nonlinear layers and final
network quality remain separate requirements.

With the hash-bound historical input reports restored, run each command into a
fresh destination at the named source versions:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_joint_raw_winograd.py --source results/raw-winograd-frontends-20261206/report.json --retirement-proof results/online-winograd-scatter-20261206/report.json --stream-proof results/raw-coordinate-stream-20261206/report.json --output results/joint-raw-schedules-20261206
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_joint_raw_winograd.py --source results/joint-raw-schedules-20261206/report.json --output results/joint-raw-audit-20261206
```
