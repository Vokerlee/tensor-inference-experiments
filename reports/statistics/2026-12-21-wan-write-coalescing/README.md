# Combining writes instead of assembling reads in a Wan convolution feeder

The [striped gather study](../2026-12-20-wan-striped-ingress/README.md)
uses four single-port 32 B banks and a two-beat read queue to approach the
schedule of an independent read port. This comparison spends local bytes on
the write side. A small input buffer can combine two or four successive
32 B input words and commit them to distinct banks on their last arrival
tick. A four-word commit leaves the other three ticks of that group free
for a full 128 B source read. The producer still supplies 32 B each tick
during an intake. The batch cannot push publication past the end of the
original 1,536 B input portion.

## Matched resources and predictions

Use the six verified archive spans, fixed direct and temporal Winograd
graphs, and the original source, matrix, FP32 feedback, inverse and
receiver dependencies. Each lowering retains its own numerical contract.
The comparison has the same 640-tick frame pitch and both published
continuous and paced portion timings. It keeps both whole and contiguous
portion dispatch choices. Compare the following at a 128 B/tick logical
read rate.

- One word per write tick with no read gather, or one or two read beats
  reserved for bank-local assembly.
- Two-word writes with no read gather or one queued read beat.
- Four-word writes with no read gather or one queued read beat.
- The previous independent-read model as a service bound.

The one-word writer can always use its bank. Without read assembly, an
ordered read can wait one beat at a time until all banks are available.
In particular its zero-buffer control can suspend a read across conflicting
write ticks. This is stronger than requiring every read to own a gap for
its entire duration. With assembly, the controller preserves ordered beat
delivery and tracks which words of each pending beat already arrived.
The input buffer charges 64 or 128 B from the same arena, including its
last arrival before commit. No additional read or write port is assumed.
The batched path requires simultaneous write enables and data delivery
to multiple banks. It does not duplicate payload in another SRAM.

The prior queue comparison suggests that whether a one-beat accumulator
can retire a source on time matters more than simply adding buffer bytes.
The new question is whether changing when the same per-bank writes occur
can match both independent-read deadlines at lower storage than the prior
two-beat gather. At the paced cadence, a change must still beat the
strong existing no-interference case to be useful. The constrained tests
protect the first and final vector outputs from the fastest archived
independent-read portion plan and compare physical reservations that
include the new buffer. The search keeps original future readers and
charges intake allocation before a coincident release. Bank work counts
are independently checked for each admitted dispatch.

The replay uses a single modeled stage at a time in each graph. It does not
measure silicon area, write-driver timing or the power cost of concurrent
bank writes. A 128 B logical source beat in this feeder is not the final
256 B matrix-argument interface. The direct/Winograd relative quality
comparison remains outside this scheduling experiment.

## Continuous intake

The table shows the smallest tested arena meeting both output dates of
the previous capacity-minimum gather witness for each lowering. A dash
means the candidate misses those dates at every tested capacity.

| Mapping | Input words per commit | Read queue beats | Total buffer | Tested arena | First / last output, modeled ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct, prior gather | 1 | 1 | 128 B | 6,784 B | 1,458 / 3,372 |
| Direct, write combining | 2 | 0 | 64 B | 6,720 B | 1,457 / 3,372 |
| Winograd, prior gather | 1 | 2 | 256 B | 14,592 B | 1,682 / 3,394 |
| Winograd, write combining | 2 | 0 | 64 B | — | — |
| Winograd, write combining | 4 | 0 | 128 B | 14,464 B | 1,681 / 3,394 |

The raw-capacity controls have no buffer and do not reach the protected
dates under shared banks. Adding one read beat to the two-word Winograd
plan still fails those targets. Adding a read beat to the four-word
Winograd plan reproduces its timing with the extra 128 B reserved and
gives no further benefit. At 16 KiB, the best tested first and final
Winograd output times with four-word combining are 1,681 and 3,394.
The independent read path still gives a first output at 1,663, with
the same final output time. No single-port option in this menu closes
this 18-tick gap at the checked capacities. For direct, the 6,720 B
two-word plan also meets the independent-read pair, which is due by
1,464 and 3,372. Independent reads themselves use a smaller arena.

For paced direct, the zero-buffer ordered plan, gather controls and
write combining all deliver at 1,612 and 3,532, so the buffer has
no timing value there. For paced Winograd at 16 KiB, two-word combining
reaches 1,715 and 3,554. It matches the earliest reported first output
of the two-beat gather on that capacity with 64 B instead of 256 B of
front-end storage. The zero-buffer suspending read already reaches
the same final date with its first result at 1,767. The paced comparison
does not establish the minimum arena for a constrained first deadline.

For this layout a compiler targeting only single-ported banks can use
write combining to preserve the previous deliverables with a smaller
front-end reservation. More storage or delayed write arbitration alone
does not reproduce the independent-port first date for continuous
Winograd in this menu. An implementation comparison needs the cost of
the parallel write enables and an independent path check on another
graph before selecting between the two structures.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50696022894)
produced the [calendars and capacity checks](result.json.gz) and rechecked
the archived no-background gather finishes, peaks and feedback bytes.
It uses only the existing archive and the standard library.

```sh
python3 scripts/check_wan_write_coalescing.py --output /tmp/result.json
```
