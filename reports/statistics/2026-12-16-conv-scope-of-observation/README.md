# Deadline scope for one paid observation across two convolution cohorts

Use the same [six service-price regimes and fixed im2col / Winograd masks](../2026-12-16-conv-lifetime-information-budget).
A session runs two cohorts sequentially. The first drains all modeled
producer and receiver state before the second starts. The price regime
is unchanged across the pair, while schedules and numerical masks can
depend on the workload. We test every ordered pair from the same
model group and filter family, including identical-pair controls.
Both cohorts use the same result capacity and service-rate setting.

The sole observer reports whether the partial-release price is zero
and costs one modeled slot. Upfront observation is available for both
cohorts. Deferred observation uses a single unobserved first schedule
and obtains the flag only after that cohort finishes. We optimize
worst additive regret relative to the sum of the pointwise optimal
cohort times. Safety either requires only the final summed whole-result
deadline, or additionally requires the first cohort deadline. The
first deadline includes any time spent observing before that cohort.

For each policy we invert the finite menu to find the largest query
cost compatible with every deadline, and the largest cost also
improving on the best safe static schedule pair. A separate scalar
replay independently verifies the workload menus, deadlines, witness
times, maximal query costs and their next-integer exclusions.

## Results

| Ordered session type and policy | Settings | Paid flag fits all deadlines | Paid flag reduces worst regret |
| --- | ---: | ---: | ---: |
| Identical pair, upfront with final deadline | 96 | 5 | 2 |
| Identical pair, upfront with first and final deadlines | 96 | 5 | 2 |
| Identical pair, deferred with first and final deadlines | 96 | 5 | 2 |
| Distinct pair, upfront with final deadline | 312 | 20 | 14 |
| Distinct pair, upfront with first and final deadlines | 312 | 14 | 8 |
| Distinct pair, deferred with first and final deadlines | 312 | 20 | 14 |

Deferral rescues six distinct sessions with a tight first deadline.
Swapping the two independent cohorts also makes an upfront query
safe in these six settings. Repetition never makes a positive
query safe if the repeated cohort has zero headroom at the worst
price. None of the distinct pairs has both members individually closed
at the charged price and enough pooled headroom, since the scenarios
share a greatest price point and the modeled times are monotone.

For one positive-filter SANA/4 to SANA/16 session, the coarse
deadlines are 398 and 788 modeled slots. An upfront query has zero
budget under the first deadline. A deferred query can take up to
nine slots without violating either deadline. Charging one slot
reduces worst regret from nine to eight. In a separate LTX pair,
deferral raises the budget from nine to 26 slots, although paying
one slot does not improve the worst-regret objective. Feasibility
and benefit are separate outcomes.

For these scenarios the largest service prices can occur together.
The safety budget of a fixed partial-release flag therefore equals
the perfect-information safety bound, for both upfront and deferred
placement. Regret still depends on which regime the report distinguishes.
The controls assume drained sessions, stable prices and serial query
cost. These are service-model results, not accelerator timing, online
measurement cost or an inference-wide latency estimate.

The first hosted attempt stopped in the independent checker because
a missing import prevented it from constructing the audit. The
[successful hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49746485904)
includes the corrected audit and deferred observation control.
The [verification record](index.json) binds frozen sources and
retained evidence.
