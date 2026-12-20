# Does fallback-first value prefetch transfer to other attention heads?

The [protected panel prefetch replay](../2026-12-20-attention-common-panel-prefetch/README.md)
found a five-tick gain on one pair in one captured P/V head when an
early panel protects the fallback's first diverging fetch. A panel
used by both paths later could not achieve that result. Check whether
a fixed compiler rule can transfer the protected improvement to the
other heads with distinct archived query pairs.

## Frozen choice rule

Use the 4-tick matrix issue profile, the 1/128 signed receiver certificate,
the 130-tick modeled full scan, 97-tick initial panel lead and the two
previous unified and split probability layouts. Keep the two exact BF16
reader obligations with 4,160 B total source reservation and one
resident value panel. Group independent candidate query pairs by
head. Use each different archived pair with the existing signed bounds
at the same divisor. The two heads with only one pair cannot serve this
paired transfer experiment.

For each head, build the strongest common static schedule across its
two query pairs with access to the same early value-only transfer.
The static menu enumerates every jointly certified pair of recipes and
all legal initial panel choices. Select a deterministic tie breaker
based on completion, peak, recipe index and resident identity. Before
the observer can deliver, execute only actions from that incumbent's
actual prefix. A value-only transfer may finish across the disclosure
boundary. Its full cost counts and its panel can be discarded on the
accepted branch. Continue the same static trace on refusal. On
acceptance use only the recipe indices from the calibration head, and
only if the existing certificate admits both rows of the new pair.
Rebuild the two continuations from the actual prefix state. Validate
that the fallback deadline still holds. The scan price and the
certificate are inherited, rather than a new measured observer.

For each pair also compute its own best fully preknown static
schedule at the same cap and with the same prefetch control. This
is an optimistic bound on a late choice in this recipe and port menu.
It can rule out a strict acceptance gain when it ties the common
static schedule. If the calibration path fails to transfer, separate
numerical exclusion from an unavailable prefix or lack of time margin.
The calibration replays the prior five-tick witness on both layouts.

Where there is independent static headroom, also give the accepted
side every recipe certified on that query pair. Keep the same frozen
incumbent prefix and the same decision tick. Exclude recipes that
cannot reproduce already issued matrix packets. A necessary link
bound charges at least one load per distinct missing panel and the
remaining preparations, returns and exact deliveries. Replay every
remaining compatible recipe that could beat the incumbent. This
ceiling relaxes the cost of choosing the recipe after the observation.
It checks the schedule's opportunity independently of whether a
single narrow recipe is portable across heads.

## Results

The deterministic incumbent prefix reproduces 733 versus 738 ticks
on the unified calibration layout and 734 versus 739 on the split
layout. The transferred narrow recipe fails certification on all six
held query pairs. The prefix rule has a different outcome when the
accepted recipe may be chosen locally from the archived certified
menu. The table shows the held pairs with strict gains. Refusal
keeps the common static deadline in every listed case.

| Head key | Query indices | Unified static → accepted | Split static → accepted |
| --- | --- | ---: | ---: |
| (512, 5, 0) | (1, 3) | 1,004 → 871 | 1,006 → 873 |
| (512, 11, 0) | (0, 1) | 871 → 738 | 873 → 739 |
| (512, 11, 4) | (0, 3) | 1,004 → 992 | 1,006 → 994 |

The first two accepted branches match the fully informed static
optima. The third retains a 12-tick advantage but cannot reach its
fully informed times of 871 or 873 ticks on the same prefix.
Two other pairs tie the independent static bound at both layouts.
The remaining held pair has one tick of ideal headroom at the split
layout, and none survives the fixed prefix. The archive is a
head-level transfer within one capture setup, not an independent
model or hardware run.

Every selected incumbent issues two common preparations and starts
its fallback panel at tick 33. That transfer ends at 161. Since no
post-prefix link operation can start earlier, these witnesses can
absorb 31 further ticks of decision delay relative to the modeled
130-tick gate while their other assumptions hold. On the first two
held gains the early transfer uses the same BF16 interval as the
calibration. On the third it uses a direct interval selected by its
own static incumbent. The result transfers the scheduling rule and
gives a conditional budget for local certification. A runtime
implementation still needs a finite recipe menu chosen without
hindsight and a priced computation to certify and select those
recipes within that budget.

## Reproduction

[Hosted CPU run 50686547630](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50686547630)
produced the [unified](unified.json) and [split](split.json) records.
Tested source snapshot `snapshot/attention-fallback-prefetch-transfer-20261220`.

```sh
python3 scripts/check_attention_fallback_prefetch_transfer.py --layout late_exact_unified --output /tmp/transfer.json
python3 scripts/check_attention_fallback_prefetch_transfer.py --layout late_exact_split_fast --output /tmp/transfer-split.json
```
