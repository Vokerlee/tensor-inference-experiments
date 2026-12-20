# When to branch a SANA residual calendar

The [SDXL address comparison](../2026-12-20-sdxl-reader-credit-delivery/README.md)
gave the controller a last-reader notification and compared it with a fixed
backing route. This experiment uses an independent residual dependency from
[SANA](../2026-12-20-sana-reusable-address-pool/README.md). Local projection
and result drains share two single-access banks with one controlled reader of
an original skip word. The added reader's identity is known at compilation.
Its ready cycle is one of two adjacent cycles from the archived scenarios.
The original residual read and the added read must both complete before the
original address can be reused. No arithmetic, projection arrivals or
forward input identities change.

## Matched comparison

Keep the 32-tick cohort deadline, one- or two-word staging, two-word
projection queue and both 5,632 B and 5,888 B reservations from the
[bank-local address study](../2026-12-20-sana-reusable-address-pool/README.md).
Test a requirement to service the added reader at its ready tick or one tick
later. Compare own-address overwrite, preceding address on the same bank,
bank-local word pooling and the existing explicit copy and fanout controls
under the same budget. Fully disjoint skip and output ranges exceed both
budgets. The forward operand and cohort geometry are archived. The additional
reader and ready cycles are controlled, and do not describe invocation
frequencies or measured SANA timing.

- The **fixed** plan reserves the bank access or the saved-word selector at
  the two possible service ticks. It uses the same ordinary command calendar
  in both cases. The extra read uses its assigned slot if ready. Enumerate
  service ticks within each reader window. Keep the original value or saved
  copy until the later slot in the common ownership calculation. The witness
  conservatively prohibits reuse while either history might still own it.
- The **causal** plan chooses a common mapping and a common physical prefix
  until the first possible notification. The clock distinguishes the two
  histories at that point. Find all states with a suffix meeting both
  deadlines in each history, then intersect those frontiers for the same
  mapping. The first possible notification follows readiness by zero or one
  tick. Dispatch of the added reader is gated by this notification. The
  one-tick control assumes an independent status path, with no SRAM charge
  for its register.
- The **oracle** fixes the mapping for both histories and separately searches
  each full command calendar with future readiness given. It provides an
  optimistic upper bound on the notification's value. One fixed bank stripe
  and staging choice must serve both histories for all comparisons.

The causal state includes the ordered read/write and both drain positions,
whether the reader has been served and whether a saved word is held.
At the boundary all reachable prefix transitions are shared by both histories.
For the bank-local pool all words on a bank are interchangeable. The search
propagates all boundary states reachable by each successor, rather than one
predecessor witness, so a suffix does not discard a common prefix merely
because of search order. These comparisons assume the archive's finite
striping and capture menu. They do not prove an optimal layout across all
bank maps or cohorts or quantify the price of generating a timing hint.

## Results

The replay matches 120 archived per-history layout feasibility checks.
Six of the 24 individual histories admit at least one plan with the required
cohort and reader deadlines. Four of those successes are paired with an
infeasible earlier arrival. The table counts pairs for which a plan must
meet the same two deadlines in both histories.

| Reader allowance | Total reservation | Separate layouts with advance knowledge | Oracle with common mapping | Causal, 0 or 1 tick to observe | Fixed reserved calendar |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 ticks | 5,632 B | 0/3 | 0/3 | 0/3 | 0/3 |
| 0 ticks | 5,888 B | 0/3 | 0/3 | 0/3 | 0/3 |
| 1 tick | 5,632 B | 0/3 | 0/3 | 0/3 | 0/3 |
| 1 tick | 5,888 B | 1/3 | 1/3 | 1/3 | 1/3 |

The separate-layout column requires both histories to pass, but allows a
different layout for each. The single passing pair is panel 17, ready at
22 or 23, with one tick of allowance and 5,888 B total. Both fixed capture
variants can issue the added read on tick 23, publish their two residual
rows by ticks 10 and 23 and finish all drains by tick 32. The dynamic
alternatives reach the same feasibility decision. At 5,632 B a bank-local
pool reaches the same cohort target for the late release of panel 17 but
fails the associated earlier release. A faster notification cannot repair
an individually infeasible deadline.

A compiler can reserve the read at the shared admissible tick for this
pair. The other pairs need a changed service window, a different resource
map, or a relaxed completion contract to make a common plan possible.
The result gives no basis for adding a runtime calendar selector to the
tested bank geometry. A setting where both histories separately meet the
same deadlines but force incompatible address or port commitments would
justify reopening that choice.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50694798514)
used NumPy 2.5.4 and produced [the result ledger](result.json). It records
the archived input hashes, the comparison outcomes and the fixed witness.
The executable uses the original optional-reader fixtures and checks each
mapping family against the archived per-fixture schedule search.

```sh
python3 scripts/check_sana_reader_calendar_commitment.py --output /tmp/result.json
```
