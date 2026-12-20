# A shared prefix for an undisclosed exact SANA reader

The [mandatory-read fanout comparison](../2026-12-20-shared-original-capture/README.md)
can tap a skip word before its address is reused when the later reader's
panel is already known. Its original scope check finds three overwritten
candidate words on one published trace. Check whether a shared schedule
can preserve the exact response for any one of the three panels without
knowing its identity before their last ordinary reads.

## Fixed resources and controls

Use the captured two-row BF16 residual graph with panels 0, 8 and 17.
At tick 23, reveal one panel or that there is no request. This is the
same last reveal tick used in the original unknown-support check.
Give the eventual exact reader the same release tick in the common
and per-panel oracle schedules. The three controlled panels and the
request time are fixtures. The trained network does not declare such
an extra consumer.

Keep the original 5,632 B budget, two result banks with one access each
per tick, at most two ready projections, and one ordered join read,
ordered write and row drain per tick. The declared staging capacity is
one or two words. Allow a concurrent read fanout or a separate bank
copy into staging, a paid dedicated snapshot slot where it fits, and
an ordinary late read from an original that has survived in SRAM. A
cached word's late read shares the output selector with residual
writes. Test the original same-address alias and an interchangeable
address pool on each bank with the same stripe for raw and output. In
the latter, a raw word can stay in its original slot after the ordinary
read while a different free slot is used by a result on that bank.
Copies to another bank, rematerialization and compressed snapshots
are outside this schedule menu.

For each layout search the reachable states before disclosure once.
Each state stores join progress, both drains and which possible
requests already have a saved raw copy. Retain the identity of each
uncaptured possible word at its raw address. At disclosure, keep
exactly the requested obligation and search each legal continuation.
A common prefix succeeds only if all three continuations and the
no-reader continuation can complete. Audit each reported witness by
assigning actual same-bank slots, checking port occupation and
replaying the captured BF16 words. Compare the original first and
second row-ready times (10 and 23) and the drained completion at 32.
Also allow rows to move at fixed final completion, then test one more
word of capacity or a relaxed completion. If a single early bit has
value, it can only distinguish one two-panel group from the remaining
panel on this support set. Test all three possible pairs with the
same deadlines and no reader included in each outcome group.

A second comparison uses the slowest completion of the individually
known requests as its final deadline. This separates lack of a common
prefix from the cost of the late access itself. Check it both with the
original row deadlines and with movable row-ready times. For each
one-bit split, a pair and its complementary singleton must both work
under the matched oracle deadline. These tests use exhaustive search
within the declared stage, issue-order and bank menus. They give no
exclusion for other representations or a different delivery interface.

Also pin one early grouping bit, distinguishing panel 0 from panels
8 or 17 (with the no-request outcome valid in either group). At the
5,632 B matched deadline keep one bank layout and one common history
up to delivery of that bit. After it, optimize the two group-specific
prefixes and still defer identifying the exact panel until tick 23.
Earlier delivery can always be ignored until a later legal tick, so
search the latest useful tick without changing the grouping.

## Results

At 5,632 B and the original row-ready times, the individually known
requests finish at 34, 34 and 32 ticks. The old 32-tick final boundary
is therefore already too early for panels 0 and 8. At the matched
34-tick boundary there is a separate information gap: no prefix for
all three requests can even reach disclosure. With movable row-ready
times, the matched target improves to 33 and the common prefix still
cannot reach disclosure. One extra word at 5,888 B restores the
32-tick target for every individually known request, but the common
prefix fails to serve all continuations by that deadline.

| Total bytes | Row-ready times | Worst known-request finish | Common prefix | Pair groups that meet the matched deadline |
| ---: | --- | ---: | --- | --- |
| 5,632 | 10 and 23 | 34 | No | {0, 17} and {8, 17} |
| 5,632 | Movable | 33 | No | {0, 17} and {8, 17} |
| 5,888 | 10 and 23 | 32 | No | {0, 17} and {8, 17} |

At 5,632 B a fixed layout with ten slots in bank 0, nine in bank 1,
one staging word and both projection credits supports the bit
split {0} versus {8, 17}. Under the declared search, tick 9 is the
last delivery that works and tick 10 already fails. Both outcomes
preserve all row deadlines and the 34-tick target while the exact
request is still disclosed at tick 23. The construction keeps live
raw values in the ordinary SRAM pool and allocates some results at
released addresses. It uses no dedicated snapshot slot. The two early
candidates share a bank. The bit allows the schedule to relinquish
one of those two originals before the first row write deadline. The
pair {0, 8} never qualifies at the matched targets.

The hosted replay reconstructs the exact old and new BF16 values for
43 witness branches including no-request outcomes. These results
separate a deadline that fails even with a known request, the minimum
information needed for this support grouping, and the final address
binding. The fixture establishes an architectural timing requirement
on a potential hint. It leaves the signal's source, transport and
availability on a real model to a separate comparison.

## Reproduction

[Recorded search and witnesses](result.json) from
[hosted CPU run 50685073331](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50685073331).
Tested source snapshot `snapshot/sana-late-reader-prefix-20261220`.

```sh
python3 scripts/check_sana_late_reader_prefix.py --output /tmp/sana-late-reader.json
```
