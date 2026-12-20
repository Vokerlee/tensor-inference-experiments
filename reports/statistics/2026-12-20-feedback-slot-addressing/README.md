# Physical half-slots for mixed-precision matrix feedback

The [SANA exception budget](../2026-12-20-sana-feedback-exception-budget/README.md)
and [Wan inverse-state rewrite](../2026-12-20-wan-inverse-shared-state/README.md)
both used 256 B narrow vectors alongside 512 B wide vectors.
This replay checks which savings survive explicit addresses
and a single 256 B/tick port for feedback state.

## Slot and transfer rules

Compare indivisible 512 B slots, paired half-lines accessed
through full 512 B transactions, and independently addressable
256 B sectors. A wide vector always uses two adjacent sectors
starting at a line boundary. All data and tag transfers occupy
the same modeled port. For full-line writes that would affect
a live mate, the comparison pays a full preservation read.
The model grants no overlap between that read and the update.
Alignment and total provision are held fixed across modes.

For SANA, map wide contexts into a line-aligned region and
the narrow contexts into consecutive sectors in a separate
region. Each addressed group of 128 contexts accesses its
lossless tag and rank record. Reserve one protected tag block
per group, 256 B with sector access or 512 B with line access.
Its mask and cumulative rank fit that block. This makes its
writes independent of other groups. Compare fixed distributed
and contiguous wide masks with the same counts. Track occupied
sector versions through K8/K16 reads and overwrites. Charge a
read-modify-write if a later subgroup still needs the old
mate or an earlier subgroup has written the new mate. The
test grants fixed addresses and mask placement. It does not
assign a dynamic exception policy or a circuit cost to rank
generation. The exact and previously modeled tagged cases
give the reference QKV deadlines.

For Wan, use the archived direct source geometry and recorded
Winograd issue order. Allocate raw input in contiguous triples
of 512 B lines, or grant a scatter descriptor carrying the
three addresses. The scatter sensitivity charges one serial
tick per gap between neighboring raw packet addresses. A
contiguous preference puts raw intervals at lower addresses
and result intervals at higher addresses as a second static
placement control. Retire a raw portion after its final
reader and carry any in-place result at the parent's address.
If a wide parent is replaced by a narrow result, the unused
sector is returned after the dispatch completes. Each
candidate retains the original intake times, FP16 conversion
cost and on-port order. Retiming adds the actual selected
address transport costs. Failure of an address heuristic or
fixed order is not an impossibility claim over other schedules.

## Subgroup ownership

A third SANA layout pads each logical 128-context subgroup
to a whole line before placing the next subgroup. An odd
number of narrow contexts costs one unused 256 B half-line.
Its physical reservation provisions the worse parity of the
tested contiguous and distributed masks. This prevents
write preservation across subgroups. The unpaired half can
still cost a padded transfer. The model uses the existing
near-core staging for line assembly and does not price a
new datapath or additional bank port.

For the two key Wan traces, also extract the allocation
lifetimes and solve static contiguous placement under the
12 KiB limit. One assignment per physical slot occupies
the same base through any eligible in-place reuse, including
a shrink after the prior reader. Search aligned addresses
with pairwise lifetime conflicts and a bounded node count.
Recheck each reported assignment at every allocation event,
then replay that exact layout on independently addressed
sectors and on the full-line-only port.

## Results

In Wan, full-slot allocation of the FP16 pair fails the
12 KiB fixed trace. Packing the pair succeeds once the
upper half of each aliased former FP32 slot is returned.
Both first-fit contiguous strategies fail on the checked
12 KiB traces. The bounded static search finds contiguous
assignments for the fused and paired paths after 60 and
6,512 visited nodes. The independent physical replay of
these assignments gives:

| Representation at 12 KiB | Independent sectors | Whole-line transactions with packing |
| --- | ---: | ---: |
| Fused FP32 | 3,548 ticks | 3,548 ticks |
| Pair of FP16 records | 3,554 ticks | 3,558 ticks |

The latter whole-line schedule spends eight additional
read beats, eight write beats and six preservation-read
ticks. Fixed intake gaps absorb all but four ticks of
this extra work. Sector addressing therefore saves
transport on the trace but is unnecessary for the
capacity reduction. The original direct plan remains
faster at this geometry. The contiguous result proves
existence for the selected traces and does not measure
the best allocation among all issue orders.

In SANA an indivisible per-context 512 B slot needs
2,360,320 B including the producer staging alone,
exceeding the 1.5 MiB budget. Packed sectors and packed
full-line access both fit positive local fallback
quotas. With the protected tags, they support up to
1,478 and 1,442 wide contexts. Subgroup-aligned full
lines support 1,441 under either tested mask placement.

| SANA phased schedule, 512 wide records | Extra payload transfer for spread, B | Q/K export for spread | Q/K export for contiguous |
| --- | ---: | ---: | ---: |
| Independent sectors | 0 | 2,684,542 | 2,684,542 |
| Packed full lines | 114,688 | 2,686,908 | 2,686,493 |
| Subgroup-aligned lines | 16,384 | 2,686,561 | 2,686,504 |

The subgroup alignment removes all preservation reads
across groups. The spread case still moves 16,384 B of
padding. In the 900,000-tick first-tile regime the best
tested zero-exception sector and line layouts finish at
2,861,025 and 2,862,970 ticks, respectively. Both beat
the 3,020,680-tick exact incumbent. At 800,000 ticks,
exact remains the only tested feasible route.

The transferable design decision is to separate the
allocation unit from the access unit. A compiler can
pair two states and constrain ownership at write-group
boundaries with full-line transactions. Sector addressing
can reduce alignment waste or port work further. Here
its modest timing difference provides no basis for an
additional independent port. These are explicit address
and service models, without a transistor, energy or
device timing result.

## Reproduction

Run `python3 scripts/compare_feedback_slot_addressing.py --output /tmp/feedback-slot-addressing.json`
using the repository NumPy pin. The [subgroup alignment
run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50585006542)
and [physical address and port replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50585067948)
agree on the overlapping schedules. The final run produced
[result.json](result.json) from `snapshot/feedback-slot-addressing-20261220`.
