# Prefetch lead versus the attention ingress boundary

## Protocol

The [joint-decision comparison](../2026-12-19-attention-joint-decision/README.md)
separates the retained observation subset from the full source arena.
Check whether an ordinary static preference to load V early resolves
the latter constraint. Reuse the two previously diagnosed partitions
and their numerical certificates. A prefetch uses the existing 128-tick
link transfer and one resident value panel. If it is incomplete at
first input arrival, it occupies the link until it completes. Resident
panel identities include the span and format from the archive. Keep
the same input arena and staged issue capacity for both static and
conditional cases. Permit either continuation's initial panel for
the shared prefetch, but protect the fastest fixed fallback obtainable
from a prefetch dedicated to that fallback. Also compare slower input
pacing and the prior 4,352 B source budget.

At 128 B/tick, the two 1,029-key BF16 rows exceed 4 KiB at tick 33.
An initial hit can release enough data by tick 32 if the V prefetch
finishes by 31. Predict a boundary between 96 and 97 ticks of lead
for the fixed schedules. Predict that a common prefetch preserves
the protected fast path when a first packet is shared, but need not
help when the first packets differ because preparation itself cannot
be executed before the guard. Use 128 ticks of lead and enough source
space as positive fixed controls. Limit the study to these two pairs,
not a new sweep of heads or tolerance.

## Results

A 96-tick lead leaves the panel ready at tick 32. The first
preparation then releases its source at tick 33, after enough input
arrives to exceed 4 KiB. A 97-tick lead makes the panel ready at
31 and the first release at 32. This is sufficient for both fixed
route pairs with the faster ingress. The limit follows from
ordering of input arrivals, first operand release and panel service.
It does not depend on the measured numerical residual.

| Source cap | Ingress B/tick | V lead ticks | Case 12 fixed fallback / protected fast | Case 21 fixed fallback / protected fast |
|---:|---:|---:|---|---|
| 4,096 | 128 | None | infeasible / — | infeasible / — |
| 4,096 | 128 | 96 | infeasible / — | infeasible / — |
| 4,096 | 128 | 97 | 949 / — | 828 / 707 |
| 4,096 | 128 | 128 | 926 / — | 801 / 680 |
| 4,096 | 24 | None | infeasible / — | 947 / 826 |
| 4,352 | 128 | None | 1,054 / — | 929 / 808 |

The reported completions are relative to the start of probability
ingress. A full prefetch moves 128 ticks of traffic earlier. Unless
that work can run concurrently with upstream operations, it gives
no 128-tick end-to-end saving. In case 21 the protected schedule
retains a 121-tick difference between its accepted and rejected
outcomes at every feasible profile. The first packet is common
to both. Case 12 has no protected plan using these partitions
even with a complete prefetch, while its independently optimized
fixed paths benefit from prefetch. It needs a different common
layout, an earlier observation, or a relaxed fallback deadline.
In the slower input profile the cold wide fallback of case 12
does not fit the source allocation, so it cannot serve as a protected
control even when an individually feasible narrow path exists.

The result gives an implementable condition for choosing a
software prefetch when the producer exposes the panel early.
It leaves the real upstream QK/softmax availability and concurrent
panel traffic open. All comparisons charge one pre-existing
resident panel and preserve the matching stream identities.
Increasing the staged-panel capacity could offer another solution
but would change the resource budget. No extra ISA operation is
required by the tested witness.

## Reproduction

Run `python3 scripts/compare_attention_prefetch_lead.py` from the repository root.
[result.json](result.json) records the exact traces and all tested resident
choices, including static witnesses. [Hosted run 50539663713](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50539663713)
uses [source 629e13ba](https://github.com/Vokerlee/tensor-inference-experiments/tree/629e13ba6e986535f92bb58f900ee0a818b87d3a).
