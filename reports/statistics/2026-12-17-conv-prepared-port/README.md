# Prepared-plane traffic and wide-value lifetimes

The [causal-width replay](../2026-12-17-conv-trial-packing) checks
whether a transformed plane of a convolution can use a K256 INT8
issue or needs two exact K128 BF16 chunks. Its operand codes and
diagnostic horizontal contrast are fixed in this comparison. The
new model charges writes to the prepared tile store and physical
reads by the guard, converter and wide fallback, with either a
shared read/write port or two fixed-order services. The same
archived sources and deterministic filters construct both hardware
lowerings. The direct im2col path uses its original raw feeder and
does not materialize Winograd planes.

The sweep uses 192 and 256 channels, two saved input cohorts, two
converter profiles, two inverse placements and two link calendars.
Two prepared tiles may reside locally. The trial modes use one
packed output slot. Retention covers a whole wide plane through
conversion launch, the late flag, or both wide transfers, according
to the policy and outcome. The separate forwarding slot for a
reread wide plane is held until both feeds complete. Bound and
period verifiers check these lifetimes, token order and exact
completed-width decisions.

## A work bound for the prepared port

For a tile of n prepared wide planes, k checked planes and a
accepted narrow planes, the reads are n+k for guard-first with
reread and n+k-a for pack-first with reread. With forwarding, each
plane needs one read. Producer-side range flags also need one
read of each plane, since the flags can be formed from data on
the mandatory write. Producer flags in this schedule become
available after the full tile write and serial finalization. One
flag per plane describes that communication contract. Reduction
cost is a declared one-tick service, and physical sideband and
energy costs require separate modeling.

At C256, a four-tile pattern has 48 live planes of 512 wide bytes
each. A common port handles 49,152 B with forwarding or producer
flags and 73,728 B if guard-first scans and rereads all planes.
At 128 B/tick, the service floors are 384 and 576 model ticks.
The matched direct period is 384. Hence the single shared port
at that bandwidth cannot yield a strict Winograd timing win for
this pattern by changing the precision selector alone. Splitting
read and write service replaces the sum bound by the larger term.

The following results use SANA/4, C256, a fast converter, local
inverse and the FFFFR calendar. Both models of guard-first and
producer flags admit the same 47 of 48 planes. The three
flag placements differ in the location of their read and
flag dependencies.

| Route, shared port | 128 B/tick | 256 B/tick |
| --- | ---: | ---: |
| Implicit im2col | 384 | 384 |
| Guard-first, scan and reread | 624 | 336 |
| Guard-first, forwarding slot | 432 | 258–260 |
| Flag available from transform write | 472 | 280 |

Times are model ticks per four tiles. Forwarding and producer
flags move the same prepared bytes. They expose different
dependencies to the shared port, so a byte count cannot decide
between them.

## A distinct bound for wide-value retention

A pack-first trial retains the original plane from the start
of its read until the overflow result. A rejected trial retains
it until both wide feed tokens finish. Let d be the read duration,
l the converter latency, g the flag duration, t the token duration,
and Q the number of wide registers. With k trials and a admissions
per pattern, the total minimum lease is k(d+l+g)+2(k-a)t. Integrating
live registers over one period gives the lower bound of this lease
sum divided by Q. For guard-first the converter latency is absent
from the minimum lease of the forwarded original. The proof
covers all schedules satisfying these same lifetimes.

On the slow C256 SANA profile with separate read/write ports at
128 B/tick, pack-first has d=4, l=16, g=1, t=2 and admits 47 of
48 planes. Its bound is 1,012/Q ticks. With one wide register the
period equals 1,012 ticks in the FFFFR schedule. Even two registers
give a lower bound of 506, above the 384-tick direct alternative.
Three registers are necessary under the stated constraints to
match direct. The lease bound alone leaves the three-register
case unresolved.

The complete replay has periods 1,012, 572 and 568 for one,
two and three retained wide registers in this split-port fixture,
compared with 585–586 for pack-first rereading. Three registers
remove the lease obstruction to matching im2col here, while other
service constraints still give a period above 384. Across all
96 slow one-register pack-first settings, the lease bound alone
excludes matching direct. It is exact for 36 witnessed periods.
All tested slow two- and three-register C256 pack-first settings
also remain slower than direct.

## Verification

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50035666698)
covers C256 without producer metadata. The
[two-width run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50035783172)
adds C192 and producer-side flags. The
[final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50036107172)
tests two and three retained wide registers for C256 and checks
the lease bound on every configuration. All overlapping numerical
facts, matched program intervals and period witnesses agree.
The final artifact records 768 Winograd programs and 16 direct
controls, with 1,508 attained repeating witnesses and 1,135,608
checked relaxed dependency inequalities. The archive index binds
all three runs and 49 source and input objects.

These are modeled service times at a common numerical graph cut,
with exact format fallback relative to the encoded source. Initial
activation quantization, measured silicon time and energy, and
generated output quality remain separate.
