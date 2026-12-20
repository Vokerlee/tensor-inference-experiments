# A shared value transfer before a P/V route decision

The [certified static baseline](../2026-12-20-attention-static-guards/README.md)
had one case in which a paid full-probability scan delayed
the format decision to tick 130. The best accepting recipe
and the certified shared fallback had already consumed their
first common BF16 stripe before that decision. In the split
layout several later direct panels still agree even though
the next preparations differ. We test whether moving such
a panel load into the wait can preserve the original fallback
deadline, using the [frozen protocol](protocol.md).

## Matched service and numerical assumptions

Use the same two 1,029-key row pairs of one head, with the
existing certificate and exact late deliveries for both
probability rows. Preserve one resident value panel, the
pre-ingress lead, the on-demand bypass, and both layouts'
4,160 B total source reservation. The extra action transfers
one value panel for 128 ticks on the same link used for
preparations and returns. Its address can be reserved before
the probability operand is ready. It overwrites the resident
slot, with no second persistent panel. A branch that does
not need a speculative panel can discard it after disclosure.
It still pays the same link service and occupancy. The exact
late readers remain unchanged.

The strongest tested static plan enumerates all certified
recipe pairs common to both captures, initial panels, and
times to place the extra action in its dispatch order.
The conditional test fixes the archived accepting recipe
and considers all tied fastest common static fallbacks.
Comparing the two holds the numerical domain, source
budget and service rates fixed. The search reconstructs
both archived full-scan winning schedules before evaluating
the additional action. Completion is the downstream
delivery deadline in the archive, including both P/V returns
and both exact probability deliveries.

## What the useful common panel fails to do

The explicit transfer improves the common static completion
from 741 to 738 ticks in the unified arena, and from 742 to
739 ticks in the split arena. Neither pinned layout has a
protected benefit at those tighter deadlines when the early
panel must serve both alternatives. In the split layout,
allowing those common later panels gives the same optimum
as delaying the extra action until after the gate. The
earliest refusal while still improving acceptance then costs
833 ticks. The shared link has idle time before disclosure,
but beneficial data must still displace a useful transaction
on the selected continuation. Sharing an exact panel
identity somewhere in the future does not ensure that its
load is the critical one to move.

## Protect the first divergent fetch of the incumbent

Allowing the prefix to fetch the fallback's next BF16 panel
[128,256) changes the result. In the split layout the two
first BF16 stripe preparations release the link at tick 33.
The fallback load runs from tick 33 to tick 161. The guard
already has its paid observation by then. On rejection the
trace exactly matches the new static incumbent, and the gate
adds no delay. On acceptance the old resident panel is
discarded. The faster direct recipe can afford the
speculative occupancy and still finish earlier.

| Layout | Strongest common static | Shared-use-only accept / refusal | Speculative accept / refusal |
| --- | ---: | ---: | ---: |
| Unified | 738 | 699 / 832 | 733 / 738 |
| Split | 739 | 700 / 833 | 734 / 739 |

The action sequence of the rejected outcome equals the
strongest static trace in both layouts. The prefetched
fallback load is the same transfer the static trace needs.
Unlike prefetching a common later panel, it avoids delaying
any fallback operation for disclosure. Both branches retain
the original BF16 data for the exact late readers. The
five-tick accepted gain at fixed refusal is under 0.7% of
the modeled cut. The result gives a constructive compiler
schedule for the archived case, with no change to the
resident panel count. The other row pair already ties its
case-specific optimum with the common static recipe. The
test supplies no evidence for a new port, a measured
observer at the modeled rate, or head-to-head generalization.

## Reproduction

[The fixed-deadline run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50636157164)
produced the [unified](unified.json) and [split](split.json)
witnesses at `snapshot/attention-common-panel-prefetch-20261220`.
[The refusal follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50636342228)
produced the [unified](unified-refusal.json) and
[split](split-refusal.json) frontiers at
`snapshot/attention-panel-refusal-20261220`.

```sh
python3 scripts/attention_common_panel_prefetch.py --layout late_exact_split_fast --output /tmp/attention-prefix.json
python3 scripts/attention_common_panel_prefetch.py --followup --layout late_exact_split_fast --output /tmp/attention-refusal.json
```

Use `late_exact_unified` for the unified arena.
