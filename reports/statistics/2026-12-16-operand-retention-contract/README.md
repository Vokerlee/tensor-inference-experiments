# Operand traffic under finite source and result retention

Two archived operator traces are held fixed while changing operand
retention. The convolution source can expire when its circular address
is overwritten. The attention value panels remain loadable from a
backing store. The receiving computation and its arithmetic stay fixed
within each schedule comparison.

## Convolution with address expiry

The [circular source study](../2026-12-16-conv-circular-feeder/README.md)
supplies two adjacent tiles, the same source bank layout for implicit
im2col and Winograd, and the earliest launch for each fixed issue cadence.
This experiment splits each word's uses across separate reads when they
are separated by at least the selected threshold. It delays each new read
until at least the preceding group's last use and charges its actual
bank slot. The threshold and the small launch-offset grid are a finite
menu. For every choice, latest matching provides the minimum peak live
words under that partition, or detects a port conflict. The independent
audit reconstructs the overwrite times from the physical address trace
and matches reads by reversed earliest deadline.

Two lower bounds apply to every policy in the declared source model.
After an address expires, a word with future uses must already be
retained. At any cut, each word used on both sides that is absent from
the cache needs at least one extra read. The earliest feasible launch
with unlimited retention cannot improve using rereads. Keeping the
first read of each word in any feasible reread schedule supplies all
later uses if retained capacity is unlimited. At a fixed issue cadence,
delaying launch can only grow the overwrite-only cache bound. Thus the
depth-32 Winograd case with one issue per tick requires at least 288
retained words even when both arbitrary reread choices and launch delays
are allowed. The one-read schedule attains the bound.

The audit checks 672 split/launch trials across 24 source settings.
Nine trials have no legal bank assignment. There are 45 trials that
reduce peak retention at the original earliest launch. For depth 256,
16 channel words, row pitch 32, alternating banks and one issue per tick:

| Path | Policy | Words read | Peak retained words |
| --- | --- | ---: | ---: |
| im2col | One read per word | 384 | 160 |
| im2col | Split uses at gaps of at least 8 ticks | 1,152 | 0 |
| Winograd | One read per word | 384 | 160 |
| Winograd | Split uses at gaps of at least 16 ticks | 448 | 128 |

The zero-cache case uses simultaneous source delivery and demand bypass
in the declared model. At depth 64, one-tick Winograd in the same geometry
has a 208-word overwrite bound. The split-at-16 candidate saves 16
retained words (240 to 224) and costs 32 additional reads (384 to 416).
Neither candidate changes the issue timestamps. These are source-stage
traffic and capacity trade-offs for an abstract bank layout. Transform
and matrix throughput, task accuracy and physical energy are outside
this test.

## Attention with retained value panels and unfinished queries

The [native attention schedules](../2026-12-16-attention-packet-selection/README.md)
supply four query rows per head across 12 DINOv3 heads. The stored
BF16/FP8 issue partitions and the matched value operand are kept
fixed. Only the issue order between rows and panel eviction can change.
A prepared panel is 32 KiB. Each demand can load its prepared panel if
it is absent, with a choice to bypass. A retained panel limit counts
copies kept between demands. A separate limit counts unfinished rows,
with space for one 128-lane FP32 accumulator per unfinished row under
local accumulation. Issue order within each row is preserved. The load
model gives no timing credit for prefetch and requires no new tensor
execution.

A dynamic program over query prefixes and resident panels finds the
minimum number of panel loads. The auditor checks every resulting
schedule. When the distinct-panel lower bound fails to settle the
optimum, it independently searches for any cheaper schedule with a
forward dynamic program. It also recomputes the reference minima for
fixed round-robin query groups. Across 540 cases there are 203 such
independent search checks and 19 strict improvements over fixed groups.

At allowance denominator 128 and one retained panel, the sums of
optimal loads across heads are:

| Unfinished rows allowed | Individual partitions | Shared partition |
| ---: | ---: | ---: |
| 1 | 148 | 180 |
| 2 | 112 | 108 |
| 4 | 86 | 54 |

The individual path uses 183 matrix issues and the shared path uses
216. With one row of state, individual saves both issues and panel
loads. With two rows of state, shared saves four loads while adding
33 issues. In the declared byte ledger, four 32 KiB loads cost more
than 33 issues at 768 bytes each. The same change of preferred path
occurs at denominator 64 with cap one: loads go from 139 versus 148
at one row to 96 versus 92 at two rows, and the issue counts are 172
versus 184. At denominator 128 with two active rows and one panel,
joint scheduling reduces loads for individual partitions from 122
to 112 relative to the fixed grouping. One resident panel and room
for four unfinished rows reach the distinct-panel lower bound for
every tested menu. This does not assign physical service time to
loading, eviction, partition changes or FP32 accumulation.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49838030909)
verifies both operators. The [archive index](index.json) binds the
input archives, code, output records and job log.
