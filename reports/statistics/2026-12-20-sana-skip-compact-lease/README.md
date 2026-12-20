# Can an exact SANA skip release capacity for a concurrent client?

The [last-read alias comparison](../2026-12-20-sana-residual-bank-last-read/README.md)
retains BF16 skip panels across two uses and reuses their original
addresses for the rounded outputs. The [continuation budget replay](../2026-12-20-sana-skip-continuation-budget/README.md)
finds savings from reversible encoding of pairs in a settled state.
This test checks a different exact representation: encode each N128
panel independently so that even a shortened panel needs just one
bank read and does not leave a decoded partner in staging. Keep the
archived two-bank capacity and ordered operations. Ask whether a
client that needs one contiguous 256 B word in each bank can hold
both words from join start through the first row's residual write.
This balanced lease is a declared capacity probe for a concurrent
client; the archive gives no such extra workload or dependency.

## Physical and timing controls

Keep the original 2,304 B per bank, the two-word projection queue,
the two staging words and the 32-tick drained finish. Verify the raw
alias schedule without the extra client, then try the same additional
lease with the original raw placement. Give the candidate a fixed
single-record exponent codec, padded to the existing 32 B unit. If
padding removes the saving, use the original 256 B raw datum with no
extra inline tag. Decode every candidate record and compare the raw
BF16 words. Compression begins after the first exact reader, when
there is no further dependency on the original raw addresses until
the join. The time from that reader to join start is not observed.

Pack each bank to the left, processing panels in ascending source
address order. Each moved or recoded panel reads the original before
its write. Since a destination never ends after the end of the source
slot, the writes cannot overwrite a future unconsumed source. Report
read and write service as two bank ticks per moved record, leaving
codec and metadata service as open costs. The initial raw footprint
exists before this compaction. During the join, model ideal fused
decode in the original one-tick read and grant metadata lookup for
free. A decoded input is consumed by the same rounded addition. Its
result still requires a full 256 B destination. Count logical live
bytes and independently try an aligned first-fit address allocation
with the client fixed at the top of each bank. Hold those addresses
until the first row is ready. This isolates persistent capacity and
address feasibility from an unverified claim about codec speed.

Also relax the pre-drain byte bound across ordered progress. After
any given number of writes through the first row, at most two further
skip reads can have vacated their storage into reserved staging.
Credit both slots and ignore ports and arrivals for that bound. Where
it permits the client, search the full existing ordered join schedule
at the 32-tick deadline with the new per-bank byte limit. Keep the
source order, two-bank stripe, one read and one write issue, fixed
projection arrivals, drain rules and the existing queue and stage
limits. If a legal byte schedule exists, check its physical addresses
separately. Failure of first fit alone cannot rule out every allocator.

A second control uses the same exact codec on the rounded output
panels before their writes. Recompute the original BF16 addition,
verify each compressed output bitwise and offer its aligned size
to the same frozen calendar and first-fit allocator. This grants
fused encode and decode in the original write and drain ticks. It
asks whether the loss of the lease is caused by restoring full-width
storage at the next graph edge. It does not assert that codec work
fits those ticks. A fixed-size slot could eliminate runtime relocation
when both formats are known to fit its size.

## Results

The 56 captures contain 448 two-row cohorts and 8,064 panels on each
edge. Every encoded panel on either edge is at most 224 B after
alignment. Each raw bank starts with 2,304 B of skip, so the raw
alias cannot admit the extra client at join start. Variable-length
input compression alone frees 288–512 B per bank and therefore
admits the client at the start on every cohort. Before the first
output drains, the full-width output replaces those savings. The
frozen schedule passes the capacity comparison at first-row ready
on only 3 of 448 cohorts and fails at some tick on all 448. The
relaxed pre-drain byte bound leaves all 448 open. Exhaustive scheduling
with the original ordered operations and ideal in-port decode still
finds no 32-tick byte witness under the lease.

| Skip and output storage | Cohorts with bytes feasible at frozen 32 ticks | Cohorts with an aligned address witness |
| --- | ---: | ---: |
| Raw alias | 0 / 448 | 0 / 448 |
| Encoded skip, raw output | 0 / 448 | 0 / 448 |
| Variable-length encoding on both edges | 448 / 448 | 228 / 448 with first fit |
| Uniform 224 B slots on both edges | 448 / 448 | 448 / 448 |

Nine 224 B slots plus the 256 B client occupy 2,272 B per bank,
leaving 32 B inside the original reservation. The uniform slots admit
an address assignment without choosing variable addresses on the
critical path. This layout uses the same fixed read, write and drain
events and reconstructs both captured representations bitwise. The
raw input still exists before compaction. The two bank calendars
charge 18 read/write service ticks per bank before the lease can
begin in this left-pack realization, even if both banks operate
concurrently. The elapsed lead needed also depends on codec service,
scratch, metadata and the actual last use of the raw input by the
first reader. The 32-tick comparison starts after compaction and
assumes codec operations fit on the join path.

The useful condition is a size contract across the storage edges
that overlap the client's lease. Shrinking the incoming value gives
short-lived space and fails when the output expands to raw before
the client can leave. Uniform reversible records across both edges
give a concrete capacity alternative for the captured cut under the
assumed service. A deployment needs a reason to guarantee 224 B or
an explicitly reserved overflow route before admitting the client.
The archive alone supplies neither an overflow guarantee nor evidence
about how much a real client benefits.

## Reproduction

[Recorded cohort results](result.json) from
[hosted CPU run 50682401516](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50682401516).
Tested source snapshot `snapshot/sana-skip-compact-lease-20261220`.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_sana_skip_compact_lease.py --output /tmp/result.json
```
