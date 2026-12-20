# A dedicated last-reader credit at the SDXL result port

The [protected P/V replay](../2026-12-20-attention-runtime-certificate/README.md)
failed to supply its observation from mandatory value reads and to
meet its P-counter budget. Test the same separation of information
and delivery on a different dependency graph. In an
[SDXL GroupNorm and Conv2 window](../2026-12-20-sdxl-late-tail-binding/README.md),
the conflicting range's last read is already an exact operation.
The proposed change is a registered completion bit from the result
port to the existing address fork. It requires no additional scan or
copy of the shortcut tensor. It still needs a dedicated control slot
and the modeled memory ordering at the fork.

## Controlled comparison

Freeze the two-producer-tail geometry, 128 B/tick DMA, result and
argument arenas of 2 MiB each, hoisted preparation, FIFO dispatch
and protected 6,160-tick store of the ready neighbor half. The two
destination branches reproduce their common issue prefix within
each delivery profile. Each computes the same exact FP32
checkpoint values in the same K order. The fork places its final
two batches either in the conflicting range after its mandatory
reader finishes, or in the existing scratch/backing route. The
backing route pays 256 KiB of extra DMA traffic including restore.

Compare the historical 16-tick check on the shared vector resource,
an ideal check with zero latency and no service demand, and a
one-tick separate control service. The latter sees a registered
credit only when the last read completes before the decision tick.
There is one outstanding tracked range. The model assumes a status
bit per tracked range plus combinational selection. It has no cost
estimate for a table of multiple live generations or a cross-clock
path. Withhold the credit until after the gate as a timing
counterfactual. This forces the same protected prefix onto the
backing branch without changing input readiness or reader work.

Add fixed backing and fixed resident-with-wait with the new
zero-cost gate to the published common fixed control. Fixed plans
get the same arena, deadlines, exactness and preparation. Compare
them by maximum regret against the best included per-fixture
schedule, then total regret. The original common static plan
remains strongest by that criterion. The comparison is over this
finite menu and archived modeled geometries.

## Results

All schedules below deliver the ready half at tick 6,160.
Lower completion time is better.

| Configured readiness | Fixed common | Historical vector check | Ideal / separate one-tick control | Withheld credit, separate control |
| --- | ---: | ---: | ---: | ---: |
| Together | 744,064 | 742,800 | 742,784 | 744,784 |
| Conflict ready first | 743,808 | 742,625 | 742,560 | 744,560 |
| Near release | 743,936 | 745,297 | 744,496 | 744,496 |
| Late release | 743,808 | 745,297 | 744,560 | 744,560 |

The early credit changes the route and avoids 256 KiB of DMA service,
using a 1,966,080 B peak result reservation instead of 1,835,008 B
for the backed choice. The mandatory last read retires at tick 5,807
in both early cases. In the other two cases it remains pending for
9,535 or 10,623 ticks at the dedicated control gate. Giving the
controller zero latency produces the same finishes. Moving the
16-tick check off the vector resource changes the phase of other
scheduled work, so the change in total ticks is not a measurement
of check latency. The replay reproduces the historical gate, retire
tick and both branch outcomes before using the alternate delivery.

Relative to common fixed placement, dedicated delivery gains
1,280 or 1,248 ticks in the early cases and loses 560 or 752 in
the other cases. The always-use-backing counterfactual eliminates
both early gains. The worst-case regret of the dedicated controller
over this menu is 1,616 ticks, against 1,280 for common fixed
placement. A cheap signal alone therefore does not justify
defaulting to the shared issue prefix. For this fixture family,
the expected-time decision depends on whether
`1280 × p_together + 1248 × p_conflict_first`
exceeds `560 × p_near + 752 × p_late`. Fixture probabilities
remain unknown. The benefit in time is local to the cut and uses
a modeled dedicated control path, not measured ASIC performance.

## Reproduction

[Bounded hosted replay 50687884215](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50687884215)
produced [result.json](result.json). It records input identities,
both destination schedules and the chosen route under each
observation delivery profile.

```sh
python3 scripts/check_sdxl_reader_credit_delivery.py --output /tmp/result.json
```
