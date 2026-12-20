# Which bank placements can realize a fixed Wan schedule?

The [independent-port replay](../2026-12-20-wan-port-readiness/README.md)
finishes the continuous Winograd cut in 3,394 ticks at 14 KiB.
The fully conflicting shared-bank search needs at least 15.5 KiB
and takes 3,458 ticks at 16 KiB. We ask whether static placement on
single-port bank domains can realize the independent calendar
at the same capacity. The dispatch and numerical order are held
fixed. The [protocol](protocol.md) distinguishes the two-domain
check and the follow-up with a third domain.

## Placement test

A vertex is a 1,536 B input portion kept through the completion
of its last reader. During the source read phase of a dispatch,
draw an edge from each source portion to each destination
whose write interval overlaps the read. The two endpoints must
use different domains to preserve that overlap. Count live
source portions per domain at every write reservation, including
an input that arrives at the same tick as a release. The sum of
the independent maxima plus a separate workspace for the existing
scratch, feedback and outputs is the physical reservation.
Address reuse within each domain is verified with explicit slots.
No new staging copy is inserted. The experiment assumes the
selected domain can supply the full read rate and that another
domain can accept the write concurrently.

## Results

| Frozen calendar | Ticks | Pooled peak | Fewest domains checked that fit the read conflicts | Source slots | With separate workspace |
| --- | ---: | ---: | ---: | --- | ---: |
| Continuous Winograd, minimum pooled capacity | 3,394 | 14 KiB | 3 | 3 / 3 / 2 | 14.5 KiB |
| Continuous Winograd, best at 16 KiB | 3,394 | 15.5 KiB | 3 | 3 / 3 / 3 | 16 KiB |
| Paced Winograd, best at 16 KiB | 3,554 | 14.5 KiB | 2 | 4 / 4 | 14.5 KiB |
| Continuous direct, best at 16 KiB | 3,372 | 7 KiB | 3 | 1 / 1 / 1 | 7 KiB |

On both continuous Winograd calendars and the direct control,
portions 6, 7 and 8 form a triangle. Each pair is incompatible
at least once. These indices are the three portions of the
same frame, so simply alternating entire frames between banks
cannot preserve the fast calendar. The paced control admits
a two-domain placement. Its best fully conflicting schedule
already ties the independent finish at 16 KiB, so separate
banks do not unlock a faster witness for that case.

The minimum-pool Winograd calendar has at least eight source
portions simultaneously live and a separate 2,560 B workspace
peak. Any count of statically separated source domains needs
at least 14,848 B under this partition, even if conflicts can
be resolved. The 3 / 3 / 2 witness attains that bound. It
replicates the fast schedule at 14.5 KiB and gives no 14 KiB
solution of this form. A [published four-group interleaver with
a charged gather queue](../2026-12-20-wan-striped-ingress/README.md)
already achieves the same 3,394 ticks at 14.25 KiB by sharing the
arena between input and intermediate values. The new placement
requires fewer logical domains in this model and a larger minimum
reservation. Area and routing determine whether that trade is
useful. The data support neither a dedicated-port requirement
for general Winograd nor a universal preference for bank splitting.
Alternate dispatch schedules, word-level interleaving and pooled
workspace are outside the impossibility statement for the fixed
calendar.

## Reproduction

[Two-domain run 50635059208](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50635059208)
uses the [frozen check](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/wan-conflict-placement-20261220).
[Follow-up run 50635171565](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50635171565)
uses the [three-domain revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/wan-three-domain-placement-20261220)
and produced [the conflict edges and address witnesses](result.json).

```sh
python3 scripts/wan_conflict_placement.py --output /tmp/wan-conflict-placement.json
```
