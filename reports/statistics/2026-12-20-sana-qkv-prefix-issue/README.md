# A declared weight prefix before first QKV issue

The [producer-lease comparison](../2026-12-20-ltx-producer-lease/README.md)
showed how a long nonpreemptive port command can defeat
an otherwise available producer window. This test derives
the competing work from the existing SANA LayerNorm-to-QKV
graph and checks whether the first K block must wait for
the entire weight group. Each candidate uses the same
two MiB operand SRAM, 1.5 MiB result arena and producer
dependencies from the [two-phase comparison](../2026-12-20-sana-cohort-qkv-release/README.md).

## Same work and storage, different readiness

Use the exact BF16 candidates from the archive, including
the early and phased schedules and both QKV retention
options. Exclude the previously unverified narrow feedback
contract. The DMA remains shared at 32 B/tick, matrix RHS
programming at 256 B/tick and matrix issue at one 256 B
operand vector per model tick. Each weight group still
occupies the same reserved argument SRAM. A prefix can
be published in place because the weight read has no
later modification and each matrix program receives
the corresponding complete K128/N128 block.

The whole-group control can use one descriptor or 32 KiB
fragments, with and without moving the first tile's
normalized-operand load before the weight chain. The
progressive candidate uses the very same DMA fragments
and changes the dependency from the entire group to
the corresponding K128 block. One variant holds subsequent
weight descriptors until the first matrix program has
completed, and the same variant is also tested with
4 KiB DMA fragments. Each fragmented DMA descriptor adds
one tick to its port service. All candidates use the same
FIFO, critical and drain dispatch choices. Additional
static controls restrict the weight group to one, two or
three output panels. Smaller groups can reread normalized
rows and therefore receive their own exact transfer ledger.
Resident operand loads remain on the result port and can
run concurrently with weight DMA. Verify the original
completion hashes for the bulk route and exact bytes and
occupied capacities for matched group sizes.

## Inspect the concrete release window

For each group, snapshot at the predecessor's recorded
completion, with the first program as the target. Count
remaining older DMA service only over commands already
issued or still declared by that preceding group, and
charge the residual of any command in flight. Add the
declared unfinished dependencies of the first program.
For the fenced prefix, audit that all commands that
execute in this window belong to the older work or to
this dependency closure. The sum of their remaining
service is a conservative upper bound for first issue
under that reservation. This count permits independent
hardware resources to overlap in the actual replay.
It assumes that other work cannot add new requests to
the protected interval. It uses no predicted changes to
activation values or consumer deadlines.

All timings are from software calendars. K order,
formats, LayerNorm and Q/K export work are unchanged.
The proposed interface needs per-block completion,
sufficient weight residency, and a scheduler that can
honor the declared prefix. There is no hardware timing
measurement.

## Results

All 24 early and 24 phased exact producer configurations
reproduce their original bulk completion hashes. Every
matched 32 KiB progressive schedule reduces final export
time versus the archived bulk control. The reductions
are 76,442–85,146 ticks with early QKV and 40,973–44,813
ticks with phased QKV.

| Fixed weight strategy | Best phased final export | Best final export with first tile by 650,000 |
| --- | ---: | ---: |
| Whole group, bulk | 2,821,080 | 3,020,680 |
| Whole group, 32 KiB DMA fragments | 2,821,323 | 3,021,166 |
| Best tested smaller whole group | 3,063,448 | 3,232,840 |
| Per-K128 readiness, 32 KiB DMA fragments | 2,780,107 | 2,940,398 |
| Reserved first K128 issue, 32 KiB fragments | 2,782,406 | 2,951,136 |
| Reserved first K128 issue, 4 KiB fragments | 2,784,072 | 2,954,440 |

For the matched early winner, first tile emission changes
from 639,554 to 604,085 ticks with the unreserved prefix.
The phased winner takes 40,973 fewer ticks to export, or
1.45% of the matched bulk completion. Both preserve the
QKV weight inventory and retained normalized rows. For
example, the best phased three-panel whole-group variant
rereads 18,040,320 B of backed activation rows versus
10,022,400 B for the prefix winner. Splitting the issue
dependency therefore keeps the reuse of the larger group
while allowing earlier matrix work.

The first QKV program of the protected winners issues
1,152 ticks after the group boundary. Its declared bound
is 2,177 ticks, including a 1,025-tick weight descriptor
and an independent 1,152-tick resident operand read.
The actual issue can use the overlap. In one later early
group, 768 ticks of a previous output store are still
in flight. Total older service is 2,176 ticks, and the
first-issue bound rises to 4,353, with the modeled
program issued after 1,793. In the phased winner the
protected bounds range from 2,177 to 3,585 ticks. In
the early winner some late groups include backed operand
reads, raising the maximum bound to 10,011 ticks.

The reserved route pays for holding later weight
fragments until initial matrix programming completes.
It keeps most of the export improvement and supplies a
checkable issue bound. Moving to 4 KiB packets adds
descriptor service without moving the numerical consumer
boundary below K128. Both protected final-export outcomes
are slower at that granularity. This supports a static
compiler/issue contract on this graph rather than an
input-dependent selector. It does not evaluate storage
with less than the full reserved weight group, or the
impact of externally injected requests outside the
declared arbitration contract.

## Reproduction

```sh
python3 scripts/sana_qkv_prefix_issue.py --phase early --family prefix --output early-prefix.json
```

Repeat for `early` and `phased` and for `prefix` and
`group`. The [calendars](result.json.gz) come from
[run 50598719482](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50598719482)
at `snapshot/sana-qkv-prefix-issue-20261220`.
