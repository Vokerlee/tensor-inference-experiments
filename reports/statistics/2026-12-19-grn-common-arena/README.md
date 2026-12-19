# A common live arena for archived GRN/FC2

## Protocol fixed before execution

Transfer the [last-read placement rule](../2026-12-19-last-read-static-controls/README.md)
to the [archived GRN/FC2 service](../2026-12-18-grn-retention-service/README.md).
The baseline chooses between retaining BF16 until the reciprocal arrives
and committing a certified projection in advance. Use the same sampled
rows, prepared weights, error certificate, serialized vector service and
matrix issue order. Use the two contrasting service profiles already
given in that report, at 40 and 48 KiB. No new quantization threshold.
Block 0 selects policies for the frozen cross-block comparison. Blocks
1 and 2 supply transfer outcomes for previously untested common-arena
admission, but their earlier independent-pool outcomes are archived.

First reject a static schedule if simultaneous live allocations exceed
the common capacity. Include input records, pair scratch, normalized
operands, output, a reserved or pending destination and an output slot
that an in-flight final issue will require. Check against two fixed
placements. One reserves worst-case scratch for the whole replay.
The other allows the original deterministic event calendar to share the
arena when its entire live trace fits. Finally enforce space at issue on
the same menu and let the existing schedule stall where necessary.
A per-event guard can alter arrival timing. Count its best outcome as a
diagnostic upper bound on the benefit of changing this static menu,
before charging hardware for computing a guard. It does not choose the
format based on future activations. Confirm the result on a fresh runner.

Predictions. Some schedules reported complete under the older record quota
will be illegal at the same common capacity. The raw route needs all
48,384 B of input records before the reciprocal, followed by space for
normalization before a final matrix issue releases input records.
Early projection can avoid that particular raw barrier by compacting
heads before final ingress. At the higher quota, test whether the
known favorable and unfavorable timing conditions still distinguish the
two routes. A validated static calendar takes precedence over a new
runtime mechanism when it permits the same completion.

## Results

All schedules on the tested menu fail or exceed a common 40 KiB budget.
For example, block 0 in-place prefix projection can finish in 5,489
ticks with a 40 KiB record quota, but reaches 41 KiB of live state.
Its 5,497-tick reserved-copy alternative also reaches 41 KiB. Enforcing
the common capacity prevents those completions with the tested dispatch
policy. The BF16 control cannot reach the reciprocal at 40 KiB. Other
blocking or recomputation schedules could have different capacity bounds.

At 48 KiB the following static selections remain feasible after charging
scratch and pending result writes. The raw path reaches 49,152 B in both
profiles. The guarded menu matches the best static row in all six
block-by-profile comparisons.

| Block | Longer ingress, raw ticks | Longer ingress, early projection ticks / peak B | Shorter ingress, best ticks / route |
|---:|---:|---:|---|
| 0 | 2,778 | 2,672 / 48,624 | 2,416 / raw |
| 1 | 2,778 | 2,672 / 48,848 | 2,416 / raw |
| 2 | 2,778 | 2,688 / 48,960 | 2,416 / raw |

Selecting on block 0 and freezing the policy reproduces the best
tested rows on blocks 1 and 2. They share the same model and service
profiles. This is a transfer of decision to two archived stages, rather
than device validation or a blinded capture. Reserving 2,816 B
for all scratch throughout execution is unnecessarily restrictive.
For example, it excludes raw at 48 KiB and delays block 0's longer-ingress
early projection to 3,201 ticks. Accounting for the individual lifetimes
supplies a stronger static control.

The guarded replay rejects the whole proposed same-tick action if any
required live allocation would overflow. The action order and source
read edges come from the parent service, including consumption of the
starting row at issue. The checker conservatively reserves a future
output slot from issue to completion. The guarded comparison supplies a
negative result for this dispatcher and menu. It does not bound an
optimal allocator or all possible reorderings on these graphs.

## Applicability

The longer-ingress GRN/FC2 saving is 3.2–3.8% of the modeled cut. The
shorter-ingress profiles favor BF16. For the earlier LTX example at 32 KiB,
the strongest archived direct route takes 40,112 modeled ticks and the
[in-place construction](../2026-12-19-inverse-pair-reuse/README.md)
takes 29,356 with unchanged port service. This is a 26.8% local saving
under its timing assumptions. For a 10% end-to-end latency reduction,
that cut would have to contribute at least 37.3% of the original
critical-path time if the rest stays unchanged. Neither the actual
critical-path share nor simultaneous physical port service has been
established. Those measurements determine whether an Edge AI hardware
proposal is warranted.

## Reproduction

Run `python3 scripts/compare_grn_common_arena.py` from the repository root.
[Hosted run 50536098970](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50536098970)
uses [source 8f4fb261](https://github.com/Vokerlee/tensor-inference-experiments/tree/8f4fb261e94b606c1f7b26ea413d2a94cb4d8db1).
[results.json](results.json) contains the original data hashes, the frozen
block-0 policy, transferred outcomes and all admitted and rejected cases.
The bounds apply to the sampled prefix computation and its declared error
model, with no new inference or accelerator measurements.
