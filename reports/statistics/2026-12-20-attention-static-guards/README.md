# Attention P/V with a stronger static fallback

The [exact late-reader replay](../2026-12-20-attention-late-reader/README.md)
showed a protected 741/862-tick pair in the unified arena, with
acceptance matching a known-certified narrow schedule and refusal
matching the archived wide schedule. Here a compiler may use any
certified static partition in the finite archived menu. This tests
whether the previous improvement survives that entitlement.

## Matched comparison

Compare the two archived row pairs of the same captured head
(case 21 and case 18). Retain the same 1,029 keys, issue timing and
exact late probability deliveries. Require the case-21 error
divisor of 128 in both worlds. The recorded integer threshold for
case 18 at divisor 64 divided by two, rounded down, yields the
same integer threshold as imposing divisor 128 directly.

For each row, check the archived grouped error bound against its
budget. The fixed solver can choose a different certified partition
for each row. It can prefetch any panel used by the fixed recipe
and retain or bypass the resident panel after a miss. Test both a
compiler that specializes by known row pair and one that freezes
the same plan across both pairs. The latter must satisfy all four
per-row certificates. Exact finite scheduling uses the archived
one-resident-panel link, two output returns and the same exact late
payload. A lower bound based on distinct panels, all preparations
and both returns prunes only candidates that cannot beat an
already feasible schedule. Verify the original wide and narrow
control traces with the existing prefetch menu.

For guarded execution, allow the best fixed schedules across both
pairs as fallback recipes. For acceptance use each specialized
optimum and the finite symmetric partition menu. Retain the
partitions certified on the accepted pair whose certificate fails
on the other pair. Failure here means no certificate, without
an inference that the actual numerical error exceeds the budget.
Measure whether an identical physical prefix and one common
prefetch can protect the fastest shared static fallback deadline.
Compare the original modeled scan of direct spans with a scan of
all probability words at 16 lanes/tick. The latter covers the
rows' full observed mass at the guard. Provision independent
observer service as in the original comparison. This model does
not charge the reduction metadata or an extra physical SRAM port.

Use the archived 4,160 B unified arena and its equal-capacity split
counterpart (4,096 B main and two 32 B tail regions at 32 B/tick).
Both exact late readers retain the original operands. The
guaranteed original probability lifetime is the same on the
accepted and rejected paths.

## Results

| Source layout | Earlier wide fallback, case 21 | Certified static, specialized case 21 | Certified static, specialized case 18 | Certified static, same recipe |
| --- | ---: | ---: | ---: | ---: |
| 4,160 B unified | 862 | 741 | 608 | 741 |
| 4 KiB plus 64 B tail | 863 | 742 | 609 | 742 |

For case 21, the best supported static recipe for both pairs already
matches the case-specific optimum. The old protected acceptance
of 741 ticks in the unified arena is therefore also attainable
by choosing a fixed certified plan. All original probability
bytes are still live for the two exact readers, including under
adaptation. The refined search does not reduce source capacity.

Case 18 retains a specialization opportunity when the compiler
must use one plan for both pairs. At the fastest common static
deadline, neither paid observer leaves a protected schedule with
strictly faster acceptance. To place the boundary, invert the
optimization: find the earliest refusal subject to strictly
faster acceptance, then optimize acceptance at that refusal time.
Use the same finite partition menu and exact physical prefix.

| Layout | Disclosure | Ready tick | Best accept at minimum refusal | Minimum refusal |
| --- | --- | ---: | ---: | ---: |
| Unified | Free | 0 | 608 | 741 |
| Unified | Direct spans only | 118 | 690 | 823 |
| Unified | All words | 130 | 702 | 835 |
| Split | Free | 0 | 609 | 742 |
| Split | Direct spans only | 118 | 691 | 824 |
| Split | All words | 130 | 703 | 836 |

With either paid scan the two branches share one resident panel
and prepare the same first BF16 stripe for both rows. Their next
preparations differ from key 128 onward. The full scan trades 39
ticks saved on acceptance for 94 added on refusal, relative to the
static shared recipe. This particular pair only improves mean finish
if acceptance exceeds 94/133, about 70.7%. The capture supplies no
deployment acceptance rate. If the pair identity or an equally
strong numerical certificate is known before scheduling, the
independently specialized static times are the stronger comparison.

These are modeled ticks from probability ingress. The full-scan
calculation gives an optimistic service envelope with independent
observer bandwidth and resident value summaries. The exact late
consumer is modeled through delivery, without executing its
downstream operator.

## Reproduction

```sh
python3 scripts/compare_attention_static_guards.py --layout late_exact_unified --output result-unified.json
python3 scripts/compare_attention_static_guards.py --layout late_exact_split_fast --output result-split.json
```

The [results and schedule witnesses](result.json.gz) come from
[hosted replay 50609790948](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50609790948)
at `snapshot/attention-static-guards-20261220`.
