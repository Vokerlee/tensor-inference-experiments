# Exact source demand after narrow operand preparation

The [source-state replay](../2026-12-17-ltx-source-state) counts raw
BF16 words and prepared INT8 packets in the same source pool. This
diagnostic adds a later consumer that requires the original BF16
words. The consumer may request either half of the source patch.
The halves use a left-right spatial split or a split along the flat
temporal and vertical source coordinate. The requested half is
known initially or disclosed before a fixed recovery slot. The
exact consumer is an added graph branch. The native LTX graph and
the prepared packets remain the ones used by the earlier study.

The two convolution lowerings reuse their archived bank reads,
preparation order, matrix acceptance times and result credits.
The recovery slot is 64 or 256 ticks after the final archived raw
read for that schedule. The report arrives either just after the
last raw read or one tick before recovery. Within each comparison,
the exact reader, its capacity outside the source pool, and the
recovery time stay fixed. Preparation and the exact consume may
release source slots at the same clock boundary. The exact branch
does not reread or reconstruct overwritten words. Its own read
ports, copy traffic, and numeric service are outside the model.

## What must remain available before the report

Before the report the union of possible exact words must remain
available. After the report only the requested half keeps that
reservation. A word already live for narrow preparation uses the
same slot for both branches.

With capacity fixed, propagate feasible launched prefixes forward
through the shared history. Propagate feasible prefixes backward
through each selected branch. A realizable policy needs one
shared prefix in the intersection of those sets. Knowing that
each branch has some prefix is weaker. We test that weaker condition
with the same pre-report union reservation, and also compute the
comparison where the selector is known from the start. The
difference between these comparisons distinguishes the cost of
holding the union from any additional cost of committing to a
single preparation history. Monotone feasibility lets the replay
find the exact minimum capacity for each contract.

## Value of knowing the selected half earlier

For the recorded 256-input-channel geometry with two N128 output
panels, the table uses the left-right selector and a recovery
slot 256 ticks after the last source read. These are byte
capacities. The early and late columns replay the same recovery
and change only when the selector is released.

| Lowering and acceptance order | No exact reader | Worst known half | 256 ticks' notice | One tick's notice | Keep both halves through recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Implicit im2col, panel-major | 230,932 | 267,796 | 268,308 | 298,368 | 298,368 |
| Implicit im2col, tile-major | 94,388 | 98,736 | 100,784 | 101,808 | 101,808 |
| Winograd, panel-major | 111,668 | 118,332 | 118,332 | 127,288 | 127,548 |
| Winograd, tile-major | 83,908 | 86,208 | 86,208 | 86,208 | 86,208 |

The first row requires 30,060 fewer bytes with the earlier report.
The last row has the same capacity with either report because the
extra retained words fit under the same peak. Thus the raw
reservation can change without changing peak storage. Each row
has the same exact payload and narrow packet sequence across its
report variants.

At 96 KiB, the previous no-reader experiment admitted im2col
tile-major on this shape. Neither im2col order fits that source
pool once the diagnostic exact demand is added with either
tested notice in the table. Winograd tile-major fits both.
This illustrates how a later exact obligation can change the
set of selectable narrow implementations even when the narrow
consumer and its numerical tolerance are fixed.

The experiments use literal calendars to verify both the capacity
calculation and the requirement that the same pre-report packet
starts support both branch continuations. The two demand branches
keep the same packet deadlines and differ only in which raw words
must remain exact.

Across 128 profiles, every exact-reader variant requires more
capacity than its no-reader baseline. In 32 profiles the causal
minimum exceeds the worst known-half minimum. In 21 profiles it
is lower than retaining both halves through recovery. No tested
profile required extra capacity for the single common packet
history beyond the corresponding separate-history bound with
the union reserved. The 432 small exhaustive controls also
showed no such gap. The common-prefix requirement still belongs
in the feasibility test. These comparisons do not establish its
redundancy in more general branch calendars.

The largest early-versus-late capacity difference was 32,328 B
for direct panel-major execution and the earlier-later source
split on the 256-input-channel geometry. At the same recovery
slot, the threshold moves from 266,040 B with 256 ticks' notice
to 298,368 B with one tick. The result depends on the interval
where raw words and already prepared packets coexist, and is
specific to the archived packet and read order.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50141009230)
reproduced the base source-state report byte for byte. It checked the
432 literal cases and 128 archived profiles using bounded shards.
The [archive index](index.json) preserves the complete shard
logs and 16 frozen source or input identities. Three earlier
attempts exceeded the CPU limit on grouped profile evaluations.
These are source-pool capacity results with modeled deadlines.
Device latency, energy and the physical throughput of a new
exact-reader path remain outside the experiment.
