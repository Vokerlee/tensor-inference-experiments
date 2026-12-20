# Transferring resumable SRAM service to the ConvNeXt gradient cut

Resuming a competing SRAM transfer across a compulsory Wan intake
recovered a 1,536-byte reservation in the
[Winograd replay](../2026-12-20-wan-bounded-grants/README.md).
Here the competing operations are internal FC2 and gradient
matrix clients, with no external intake deadline at that cut.
The experiment checks whether a resumable request still helps
with the same number of ports and the same exact operands.

## Fixed controls

Use the fastest published native schedules for packed storage,
raw DMA and the addressed raw bridge at 10 and 16 B/tick, with
256 B/tick result SRAM service and the original source and result
capacities. Preserve all native resource orders, live addresses
and the FC2 and gradient arithmetic. Replay the original archive
hashes on both GRN inputs, including the independent capture.
The two inputs share the same graph geometry. Neither has a
native backward execution trace.

Anchor release to three published milestones: the early FC2 result,
128 ticks before the first addressed late read, and 128 ticks
before the first packed gradient result. For each phase issue one
request carrying 34 or 138 ticks of result-port payload, drawn
from the [repeated-grant study](../2026-12-20-result-port-burst-contract/README.md).
The common deadline is release plus the payload, two setup ticks
and the largest native operation on the result port (256 ticks).
Compare one whole grant with two ordered equal pieces, each
charged two setup ticks. A request cannot preempt an already
started native operation. Other endpoints stay locked during
their native transfers.

Before retiming, look for a whole grant or both pieces in gaps
that preserve every native start timestamp. Then enumerate all
legal placements of the one or two grants between native
result operations. A fixed sequence can start each inserted
grant as early as its release and predecessor permit. Delaying
it cannot improve the dependent endpoint times in that sequence.
The first gradient must be no later than the best packed
contiguous-grant witness. Minimize final gradient time subject
to that requirement and compare across all three storage routes.
Verify each winning schedule by replaying the complete dependency
graph and checking the original address and operand leases. This is
an exact insertion comparison over the frozen resource orders.
It does not jointly recompile the native task orders.

## Results

The addressed raw route remains the fastest eligible route
in all 12 settings per capture. The two captures give identical
endpoint times. The best two-piece grant strictly improves final
time once per capture, ties six times and loses two ticks five
times. In the ties and losses the best whole grant is sufficient
at the same arena reservations.

| Effective bridge B/tick | Request phase | Payload ticks | Whole: first / final ticks | Two pieces: first / final ticks |
|---:|---|---:|---:|---:|
| 16 | Before first late read | 138 | 4,916 / 7,676 | 4,904 / 7,664 |
| 10 | Before first late read | 138 | 5,490 / 8,750 | 5,492 / 8,752 |
| 16 | Near first packed gradient | 138 | 4,904 / 7,804 | 4,904 / 7,806 |

At 16 B/tick before the first late read, the no-retiming gap test
permits two pieces and excludes the whole grant. The winning grants
are [4194,4265) and [4482,4553), with five native result-port
operations between them. The 12 ticks recovered are 0.16% of
the best contiguous-grant final time. This witness changes neither
storage placement nor peak capacity. In the packed control at
the same release and deadline, the whole request fits only after
retiming native operations, yet both observed outputs retain their
uncontended times. A failed gap test by itself therefore does not
imply slower outputs or more storage.

The phase that helps on ConvNeXt supports the same architectural
mechanism as Wan. The capacity saving remains specific to the
Wan case, where a compulsory intake sets the live-set deadline.
The small ConvNeXt gain needs neither a runtime format decision
nor a new port. The model prices setup and preserves the payload.
It does not charge pause-context storage or establish a
whole-network speedup.

## Reproduction

[Hosted replay 50663171847](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50663171847)
used `snapshot/gradient-bounded-grants-20261220` at
`ee404cab3e2e6f10deede6fe1cebece55b0b73ee`.
[Archived outputs](result.json.gz) hold input digests, specific
grant windows and comparator results.

```sh
for cohort in primary independent; do
    for bridge in 10 16; do
        python3 scripts/check_gradient_bounded_grants.py --cohort "$cohort" --bridge "$bridge" --output "/tmp/gradient-grant-$cohort-$bridge.json"
    done
done
```
