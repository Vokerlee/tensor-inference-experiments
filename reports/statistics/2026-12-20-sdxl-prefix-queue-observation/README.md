# A visible DMA request does not necessarily change prefix placement

The [two-output SDXL calendar](../2026-12-20-sdxl-groupnorm-prefix-window/README.md)
shares a spatial GroupNorm fence across two consumers. Its best static
placement changes from one FP32 checkpoint at 32 B/tick to two
resident checkpoints with compact BF16 output at 128 B/tick.
The [Wan decision study](../2026-12-20-wan-second-frame-guard/README.md)
showed how the timing and storage of an observation can matter.
This test asks whether the placement also changes when queue demand
varies at a fixed port rate on a different dependency graph.

## Controlled shared-port demand

Keep two Conv2 outputs and the original channel-first nine-K128
prefix. Use the existing two- and four-producer-tail calendars with the
same arithmetic, two 2 MiB operand and result arenas, and fixed
ordering within each output reduction. Inject one 512 KiB descriptor
on the same exclusive DMA. Its release is either at entry, after the
penultimate producer and its backing/statistics updates, or at the
final GroupNorm root. These requests represent controlled contention,
with no claim about their frequency in an SDXL execution.

Check the original 42 commands and allocation variants and two
additional one-prefix recipes that place their checkpoint at the
first opportunity. Each candidate gets the best of the existing
three dispatch priorities. The quiet worlds reproduce every
original completion hash. Compare an early descriptor lookup with the
best recipe per world and with a fixed recipe across all four worlds
at each geometry. An entry policy knows only an entry descriptor
or its absence. Late releases use the quiet choice. The per-world
control can retime the same candidate menu.

For the later decision, share the first committed checkpoint
and all preceding FIFO issue work. After the penultimate producer
and its required updates, charge 16 vector ticks to inspect the
available DMA descriptor. Gate the next producer and optional
second contraction on that inspection. The second branch preserves
two exact checkpoints via the existing output-address compaction.
The first branch retains only the already committed checkpoint
and defers the second contraction. Audit identical issued prefixes
and elapsed phases up to the fork. A released descriptor provides
its remaining service; an unreleased descriptor provides no signal.
The quiet and near-fence profiles choose the branch for absent
and pending descriptors. Reuse that choice for entry and late
profiles.

## Results

A single placement and dispatch priority match the per-world
placement optimum for all four release conditions on each tested
geometry. Peak result allocations for the winning one- and
two-checkpoint placements are 1,703,936 and 1,966,080 B.

| Tail tiles | DMA B/tick | Fixed placement | Quiet | Entry | Before last producer | After stats |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | 32 | One checkpoint after first producer | 978,608 | 991,920 | 988,288 | 991,920 |
| 4 | 32 | One checkpoint after third producer | 1,469,040 | 1,482,352 | 1,478,720 | 1,482,352 |
| 2 | 128 | Two resident checkpoints | 736,144 | 740,240 | 740,240 | 740,240 |
| 4 | 128 | Two resident checkpoints | 1,124,944 | 1,129,040 | 1,129,040 | 1,129,040 |

The before-last-producer request is visible at the priced fork with
16,368 or 4,080 service ticks remaining. Both branches share the
observed prefix. Taking the second checkpoint is better within that
restricted fork in every tested world, with or without a visible
descriptor. Even that branch trails the strongest static control by
3,280–27,296 ticks. The comparison includes both the earlier
commitment to the first checkpoint and the new guard, so this gap
is not an estimate of the observer's cost alone.

At 128 B/tick all three requests add exactly 4,096 ticks to the
winning static calendar. At 32 B/tick the release phase changes the
increment to 9,680 or 13,312 ticks, but not the winning placement.
For these conditions, queue demand changes the finish without
changing the decision. Reopening the branch requires a mechanism
that changes relative feasibility or service, for example co-resident
occupancy consuming part of the 262,144 B difference in result
reservation. The positive Wan case instead observes a quantity
directly related to the extents of the proposed representation.

Ticks are calendar-model units. Port arbitration, retained FP32
state and all added traffic are modeled. The tested candidates
and three list scheduling priorities define the comparison.

## Reproduction

```sh
python3 scripts/sdxl_prefix_queue_observation.py --dma 32 --output result-32.json
python3 scripts/sdxl_prefix_queue_observation.py --dma 128 --output result-128.json
```

[Results](result.json.gz) come from
[run 50593098615](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50593098615)
at `snapshot/sdxl-prefix-queue-observation-20261220`.
