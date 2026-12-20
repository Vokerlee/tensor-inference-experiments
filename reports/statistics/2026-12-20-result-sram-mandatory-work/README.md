# Mandatory work before a reader tightens the result-SRAM placement test

The [archived route certificate](../2026-12-20-result-sram-route-certificate/README.md)
compares local activation retention and DMA backing before running a
scheduler. It uses a feasible static finish to rule out any competitor
whose lower bound exceeds that finish. The earlier sampled release
windows abstained on all six SANA profiles. This test asks how much
of the gap is due to the sampled windows and how much is due to the
way the release and tail were calculated.

## Frozen comparison

Rebuild the archived calendar for every retained SANA configuration
and replay the existing ConvNeXt GRN/FC2 route menu on both captures.
The numerical contracts, modeled ports and slot and storage budgets
are unchanged. For each family use the best already archived feasible
finish. Hold these upper bounds fixed for all three tests. Report
which choices the certificate makes before scheduling and when it
still needs the full static scheduler.

1. Reproduce the archived sampled-window bound on SANA and the
   archived port workload bound on ConvNeXt.
2. Keep the path-based release and tail and remove release-anchor
   sampling. For each exclusive resource form a witnessed window
   with head, tail and the sum of durations of jobs bracketed by both.
3. For each task count mandatory ancestors on each resource, once per
   distinct job. Their service must have completed before the task
   starts. Use the maximum of that service and the predecessor
   bounds propagated through the graph. Mirror this calculation for
   successors. Recompute the same window with these strengthened
   releases and tails. Sum bounds only across an explicit phase
   barrier.

The implementation searches each resource with a preemptive
release/tail relaxation and reconstructs an explicit overload
witness independently. Its recorded lower bound is the head plus
the tail plus the witnessed exclusive work. Archived timestamps
are used as feasible finishes and are never inserted as release
times. The certificate accounts for each resource separately and
does not jointly optimize contention between resources.

## Transfer to ConvNeXt GRN/FC2

Both archived captures yield the same decisions. Replayed finishes,
storage peaks and completion digests match the published witnesses
for every candidate.

| Result service (B/tick) | Best static witness | Archived rule | All windows | Mandatory work + all windows |
| ---: | --- | --- | --- | --- |
| 256 | Resident raw | Resident raw | Resident raw | Resident raw |
| 128 | Resident raw | Resident raw | Resident raw | Resident raw |
| 64 | Resident raw | Defer | Resident raw | Resident raw |
| 32 | Exact packing | Defer | Defer | Defer |
| 16 | DMA raw | Defer | Defer | DMA raw |

At 64 B/tick, all windows exclude both alternatives to the 11,348-tick
resident witness. The packed lower bounds are 11,431 and 11,432
across the captures. At 16 B/tick, mandatory work raises the packed
lower bound to 42,253 ticks, nine above the feasible raw DMA plan.
The resident lower bound is 43,780. At 32 B/tick, the new bound rules
out the resident route, but DMA may still finish as early as 21,506
against the 21,632 packed witness. That residual ambiguity prevents
claiming a packed winner before scheduling.

## SANA LayerNorm-to-QKV

With wide DMA and a local bridge of 64 or 16 B/tick, the
resident route's lower bound rises from 1,252,880 ticks with
sampled windows to 1,259,020 with all windows. The archived
DMA witness finishes at 1,253,038. The wider search alone
therefore certifies backing, and the extra predecessor and
successor work raises the resident floor to 1,262,756.

The wide-DMA profile with a 256 B/tick bridge still defers.
The strengthened resident bound of 1,244,452 leaves 8,586
ticks below the DMA witness. With narrow DMA, the best
backing floor rises from 2,694,528 to 2,703,744. It remains at
least 160,193 ticks below the best resident witness across the
three bridge rates. Extending the anchor search gives no
gain in those narrow profiles. The size of the residual gap
makes single-resource release-window refinements a weak
candidate for settling the placement there.

In total, the archived bounds give a strict choice for 4 of
16 captured profiles. Full windows give 8, and adding
mandatory predecessor and successor work gives 10. The
stronger stage adds decisions on the ConvNeXt topology.
Use the cheaper full-window screen first. The expensive
causal-work pass is a candidate when a placement remains
unresolved. Its compilation cost at larger graph sizes was
outside this comparison. The resolved cases certify only the
declared static menus and their modeled resource service.

## Reproduction

[Bounds, witnesses and input digests](result.json.gz) combine
the three successful jobs of
[hosted run 50600681425](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50600681425).
Tested source snapshot `snapshot/result-sram-mandatory-work-20261220`.

```sh
python3 scripts/result_sram_mandatory_work.py --cohort narrow --output /tmp/sram-narrow.json
python3 scripts/result_sram_mandatory_work.py --cohort wide --output /tmp/sram-wide.json
python3 scripts/result_sram_mandatory_work.py --cohort convnext --output /tmp/sram-convnext.json
```
