# Exact periodic convolution mode choices

Repeat the 16 four-tile cohorts from the [buffered service
comparison](../2026-12-16-conv-cohort-service) under the same
matched numeric certificates, warm source acquisition, input
and result reservation rules, stage orders, converter credits
and service rates. Each tile has four declared choices:
independent, shared or joint im2col, or certified Winograd.
A mode sequence is fixed for one cohort and then repeated.

Enumerate every distinct path sequence, merging identical
timed profiles within each tile. Certify the period by
equality of normalized live resource state at repetition
boundaries. Among the minimum periods, choose the sequence
with the earliest first-cohort completion. A separate verifier
reconstructs the timeline and boundary states for every
candidate using precedence graphs, and checks the reported
minimum period and its first-cohort tie break.

## Results

The audit verifies 11,792 distinct periodic sequences in
256 settings. Every sequence repeats its normalized state
by its second cohort. No sequence improves on the best
of the [six previously checked policies](../2026-12-16-conv-periodic-cohort-service)
in its setting.

| Comparison | Settings out of 256 |
| --- | ---: |
| Exact periodic mixture faster than every uniform policy | 4 |
| First-cohort optimum has a slower period than the periodic optimum | 16 |
| Best-period sequence finishes the first cohort later than the first-cohort optimum | 14 |

The best advantage over a uniform policy is four modeled
slots per cohort. In the positive LTX-256 witness with one
input slot, 20,480 bytes of fixed result reservation and
the slower service profile, Winograd followed by independent,
shared and independent im2col completes the first cohort
at slot 453 and repeats every 450 slots. The best
uniform sequence (shared or joint direct) repeats every 454.
Uniform Winograd repeats every 460 in that setting. For the
finite four-tile comparison, a mixture improved over the
best uniform policy in 20 settings, by as much as 17 slots.
The first-cohort objective and steady period are therefore
distinct under the same resource model.

The result is exact for fixed repeated four-tile sequences
using the declared candidates. It does not certify the
optimum over policies that change their mix from cohort
to cohort. The workload consists of independent warm source
tiles, captured activations with synthetic filters, and
conditional service rates. No measured cycles, energy,
cross-tile spatial reuse or causal selector costs are
claimed.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49733363359)
verifies all periodic sequences. The [archive index](index.json)
pins the earlier cohort cases, full periodic certificates,
source and original compressed log.
