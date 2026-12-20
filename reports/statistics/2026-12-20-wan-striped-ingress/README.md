# A two-beat gather queue recovers independent-port timing on Wan

[The port-readiness comparison](../2026-12-20-wan-port-readiness/README.md)
bracketed continuous ingress with a fully conflicting bank model and
independent reads. This replay asks if a small, paid gather queue on
single-port banks can recover the timing of independent reads.

## Physical access model

Retain the six verified archive spans, fixed continuous arrivals, both
convolution graphs, source dependencies, arithmetic order and paid FP32
feedback. Stripe each contiguous 128 B source beat over four groups of
32 B. The 32 B/tick writer visits one group at a time in striped order.
Each group serves at most one read or write per tick. When the writer
occupies a group, the other groups can fill words of at most the next
one or two original read beats. The queue releases a beat only when
all four words are present and preserves read order. No extra copy into
another SRAM is needed in this placement. The queue reserves 128 or
256 B inside the common capacity budget throughout the replay.

The planner compares frame and ordered portion dispatch separately
at the same ingress phase, including waiting for whole operands when
that is faster. Once a dispatch begins it gathers its source beats
before the existing arithmetic and result service. The finite calendars
are checked for data dependencies, service per bank, write reservations
and total capacity. The reported minimum covers this fixed stripe,
fixed queue and dispatch menu. The model assumes independent group
addresses, routing from groups to queue slots, and equal-depth striping
of activated source extents. It charges the queue's bytes. Routing,
control timing and allocation amid other live layers need an
implementation check.

## Results

Each cell gives **earliest model ticks at 16 KiB / minimum KiB**.
All minimum-capacity witnesses finish at the displayed time.

| Mapping and dispatch | Fully conflicting groups | Four groups, 128 B queue | Four groups, 256 B queue | Independent read |
| --- | ---: | ---: | ---: | ---: |
| Direct, whole | 3,408 / 6.5 | 3,408 / 6.625 | 3,408 / 6.75 | 3,408 / 6.5 |
| Direct, portions | 3,408 / 6.5 | 3,372 / 6.625 | 3,372 / 6.75 | 3,372 / 6.5 |
| Winograd, whole | 3,458 / 15.5 | 3,458 / 15.625 | 3,458 / 15.75 | 3,458 / 15.5 |
| Winograd, portions | 3,458 / 15.5 | 3,413 / 15.625 | 3,394 / 14.25 | 3,394 / 14 |

Direct needs one beat of gathering to match the independent-read
latency. With Winograd, one beat improves latency but raises the
minimum relative to the fully conflicting control. The second beat
allows the necessary paired source reads to finish early enough for
retirement. It saves 1,280 B relative to the 15.5 KiB control after
charging the full queue. The 14 KiB Winograd cutoff remains a case
where independent service reaches a feasible plan and the striped
candidates cannot. A design that merely adds bytes without changing
activation read service cannot beat the 3,458-tick fully conflicting
control at 16 KiB. For direct at a strict 6.5 KiB, bypassing the
queue remains necessary in the shared-bank choices.

This comparison preserves each route's own numerical reference.
It supports a conditional single-port frontend design at one
archived cut. The end-to-end benefit, hardware cost and numerical
choice between the two lowerings remain outside the experiment.

## Reproduction

[Model calendars, archive hashes and capacity witnesses](result.json.gz)
from [hosted CPU run 50599796279](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50599796279).
Tested source snapshot `snapshot/wan-striped-ingress-20261220`.

```sh
python3 scripts/wan_striped_ingress.py --output /tmp/wan-striped-ingress.json
```
