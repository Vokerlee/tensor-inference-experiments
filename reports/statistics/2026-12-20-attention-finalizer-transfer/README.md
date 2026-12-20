# Does the fixed P/V finalizer transfer across heads?

The [square finalizer](../2026-12-20-attention-finalization/README.md)
gave a 44 B and tick-36 service witness for one attention head.
This audit freezes the accepted pair of partitions, divisor 128,
24-bit counter grids, 40+16-bit early payload, normalized final
comparison and all resource assumptions. It tests all six
archived heads at resolution 512 with 1,029 keys, including
the design head. Each head contributes four captured probability
rows. All six ordered-by-index pairs of two rows are considered.

For each row, calculate the original archived grouped certificate,
the known-scale moment bound and the frozen finalizer result. Name
the first reason the recipe is excluded. Separately compute the
exact format-induced P/V error with the same matched V, by
summing residual products for each output coordinate. This measured
error is a retrospective diagnostic. The runtime rule cannot use
it by performing a second P/V product. Its scope is the replacement
error under the matched arithmetic, without further layer effects.

For each head with an accepted pair, find the fastest certified
static recipe that covers all candidate pairs. The compiler may
use different partitions for the two row positions and all useful
prefetched panels. Its per-position numerical intersection follows
which captured row can occur at that position. Where a head has
both accepted and rejected pairs, also find the fastest static
refusal recipe covering the rejected subset within the protected
memory limit. Check those recipes and the common-static ties
against the unchanged 36-tick decision. They keep both exact late
BF16 readers and must meet the common static deadline on refusal.
We grant the compiled V metadata and keep the modeled finalizer
service rather than asserting a hardware implementation.

## Results

| Call / head at resolution 512 | Accepted rows | Accepted pairs | Certified common static, unified | Protected gain, unified |
| --- | ---: | ---: | ---: | ---: |
| 0 / 0 | 4 / 4 | 6 / 6 | 608 | None needed |
| 0 / 4 | 4 / 4 | 6 / 6 | 608 | None needed |
| 5 / 0 | 0 / 4 | 0 / 6 | – | No certified acceptance |
| 5 / 4, design head | 3 / 4 | 3 / 6 | 741 | 608 / 741 |
| 11 / 0 | 1 / 4 | 0 / 6 | – | No certified acceptance |
| 11 / 4 | 0 / 4 | 0 / 6 | – | No certified acceptance |

Every row admitted by the original grouped certificate remains
admitted by the frozen observer. No held row was first rejected
by the counter format, finalizer payload or square comparison.
The design head retains three accepted pairs and three refused
pairs, including its original 608/741-tick protected pair.
The equal-capacity split arena gives 609/742. Neither protected
choice transfers to another tested head. The two heads with full
acceptance already run the fast common static recipe at 608
ticks in the unified arena, or 609 in the split setting.

All 24 rows meet the measured format-induced error budget for
this recipe. On the 11 held rows rejected by the grouped
certificate, the largest measured error is 46.5% of the budget.
Thus the important loss of coverage in the held heads occurs
before the compact finalizer. A tighter receiver certificate
could enlarge the feasible static set too. The hindsight error
diagnostic supplies no evidence that a different runtime
selector would beat that stronger baseline.

Run `python3 scripts/verify_attention_finalizer_transfer.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50627016674)
produced [result.json](result.json) from
`snapshot/attention-finalizer-transfer-20261220`.
