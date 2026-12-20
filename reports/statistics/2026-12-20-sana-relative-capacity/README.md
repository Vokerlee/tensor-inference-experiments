# Live capacity and static address reuse at the SANA residual

The [GRN capacity check](../2026-12-20-grn-relative-capacity/README.md)
depends on the normalized-row lease keeping a set of raw records
live through a later issue. The [SANA residual archive](../2026-12-20-sana-residual-bank-last-read/README.md)
has a different dependency. An ordered per-panel read consumes the
original skip, and a downstream reader can start only after all
nine panels of its output row have been written. The old comparison
charged fully reserved address ranges for alias and separate output.
We test the task-relative rule on logical live words, and audit
whether a smaller fixed address assignment can use the same banks.

## What the three checks count

The relaxed compiler graph preserves fixed ingress times as release
lower bounds, the read and write orders, per-bank service, and the
row drain barrier. It relaxes the projection queue and stage
limits and the shared drain issue cap. It uses no interleaving
from a chosen optimal schedule. The same [deadline checker](../2026-12-20-graph-deadline-screen/README.md)
computes absolute compulsory intervals and the required values at
a task start. The model covers two nine-panel rows, each panel
occupying one 256 B word. The 18 original skip words are already
available at the start. A skip is live until read. At the end of
that read it gives way to the pending result. The result remains
live until its downstream read, or until final delivery for the
no-drain control. Ready projections count separately until read.

For 40 archived configurations, repeat the independent exhaustive
calendar search before adding any bound. Match its feasibility,
completion and chosen trace exactly. Then enforce a common logical
limit at the beginning of each tick and find the smallest limit
that preserves the original optimum. This limit counts live
values and does not itself assign them addresses or charge a second
word for a write in flight. The exact search still accounts for
its declared vector staging and projection queue limits.

A separate addressed replay uses the original balanced bank striping
and writes each output at the previous panel's skip address on that
bank. The first output on each bank uses one spare panel address.
The mapping is fixed in advance. The replay checks every read,
write and drain for identity and overwrite, without changing its
bank or tick. This uses a different address from the panel's own
skip. It does reuse released input addresses. The BF16 operation
and source values are the ones verified in the original comparison.

## Results

The task-relative lower bound is 19 live words, or 4,864 B, for
every mapping. At the first read all 18 skips and the first
projection coexist. At each row's first drain the relative rule
guarantees nine completed outputs, or 2,304 B. It yields the same
bound for alias and separate address ranges. At the 32-tick
two-bank deadline, the absolute bound is 3,584 B for the shared
stripe, and it falls to zero with another 16 ticks of slack. The
relative bound excludes the 18-word candidate in both cases.

Of the 40 configurations, 32 preserve their best completion at
19 logical words, including 19 ticks without the drain and 32
ticks with the drain on two banks and the fast input stream.
Four configurations with one bank and fast arrivals miss the
two-word projection queue even without a logical cap. With a
deep queue their four counterparts require 27 logical words to
preserve the optimum. The 19-word lower bound alone misses that
service-induced pressure. At two banks, imposing an opposite
output stripe raises the fast drained completion to 34 ticks
with the two-word queue while the same-stripe controls take 32.
All use the same logical capacity bound.

For the two-bank, 32-tick case with a two-word projection queue
and two staging slots, the address audit separates the old
two-range control from a compiler alternative:

| Address assignment | Skip and result address bytes | Including queue and stage | Drained completion |
| --- | ---: | ---: | ---: |
| Reuse each panel's own skip address | 4,608 B | 5,632 B | 32 ticks |
| Reuse the preceding skip address on each bank | 5,120 B | 6,144 B | 32 ticks |
| Reserve full separate input and output ranges | 9,216 B | 10,240 B | 32 ticks |

The reusable range therefore saves 4,096 B even when a panel
may not overwrite its own source. Keeping the same bank per
panel is necessary for reusing the checked schedule. The footprint
difference between these mappings is a fixed address assignment
effect, while the bank service and intake limits set the timing.
The experiment excludes gates, normalization workspace and
control state as in the parent and does not evaluate arbitrary
physical allocators or whole-layer latency.

Run `python3 scripts/verify_sana_relative_capacity.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50621816200)
produced [result.json](result.json) from `snapshot/sana-relative-capacity-20261220`.
