# Shared result SRAM as an alternative to exact activation packing

The [streamed producer comparison](../2026-12-20-gradient-streamed-landing/README.md)
found an exact packed layout that saves 1,408 model ticks when
backing operates at 4 B/tick. It pays FP32 feedback at 256 B/tick.
This experiment adds a shared result-port constraint and tests
a competing use for spare result SRAM. Both plans must deliver
the same exact BF16 operand to the late gradient GEMM.

## Controls

Use the first archived cohort and the independently derived GRN
block from the previous trial. Retain the same post-statistic
producer, early FC2, late gradient work, two early traversal
orders, activation arena, ingress slot choices, three dispatch
priorities and three placements for selected raw packets. The
backing path stays at 4 B/tick. An additional raw plan redirects
only its displaced activation packets to spare result SRAM:

- Read each displaced 512-byte raw packet from the activation
  arena as before and write it into result SRAM.
- Hold those bytes until the late reader. Charge their reads on
  the same exclusive result port that carries FP32 feedback,
  early outputs and gradient results.
- Stage into the same gradient argument layout as in the
  original raw plan.

This assumes that the existing move path can address result
SRAM directly from the activation arena and stage result SRAM
into the argument arena. The model pays both endpoint services.
It assigns no additional shared-link occupancy, bank conflicts,
or crossbar setup. Model width represents available aggregate
service on this one port. It does not specify a physical bank
organization. The resident-bytes upper bound reserves all late
results, all early results, one array's live FP32 feedback when
used, and all displaced raw packets through the end of the cut.
The raw packets and FC2 and gradient results have separate
addresses. Scanning result rates therefore tests service under a
fixed capacity budget.

At 256 B/tick reproduce all old packed and DMA-backed candidates
by their exact finish times, activation-arena peaks and
completion hashes. For every new schedule, audit task precedence
and exclusive service. Record a critical chain including immediate
same-port predecessors in the realized calendar. Its duration sum
must equal finish time. A chain describes a feasible schedule and
its delays and can change when scheduling priorities change.

## Results

Both input sets give these best feasible schedules in the
enumerated family. Every winner uses K-major and two ingress
slots. Counts are model ticks.

| Result port B/tick | Packed, no backing | Raw through 4 B/tick DMA | Raw through result SRAM |
| ---: | ---: | ---: | ---: |
| 256 | 10,860 | 12,268 | 6,872 |
| 128 | 11,116 | 12,528 | 7,430 |
| 64 | 13,833 | 14,318 | 11,348 |
| 32 | 21,632 | 21,804 | 22,084 |
| 16 | 42,366 | 42,244 | 43,780 |

The raw result-SRAM variant needs 15,360 B of extra result
storage and 30,720 B of result-port transfers. Its conservative
result-storage bound is 457,728 B of 2 MiB. Its activation-arena
peak is 58,368 B of 58,584 B. This is a capacity reassignment
within the supplied budgets.

At 256 B/tick, raw result-SRAM beats packing by 3,988 ticks.
Keeping the same issue order and adding up to 3,987 ticks of
serialized delay still suffices for a strict win against that
packed witness. This is a conservative budget for the missing
move-path costs, conditional on placement and addressability.
At 32 B/tick the raw result-SRAM port needs 21,696 ticks of
work, already more than the packed feasible time. Packed also
beats the best enumerated DMA-backed raw schedule by 172 ticks
at this point. At 16 B/tick, DMA-backed raw wins. This places
the useful packing region within a service-dependent regime
and leaves the exact crossover between tested rates open.

The packed critical chain at 256 B/tick includes 1,952 ticks
of raw landing and 276 ticks of late decoding, with no FP32
feedback on that chain. At 32 B/tick it includes 7,552 ticks
of feedback and 12,288 ticks of gradient returns. Merely
charging the aggregate feedback traffic at its nominal rate
would miss the switch in which work limits the whole calendar.

Check result-SRAM addressability and the effective shared
service before proposing a codec or interface change. When
both moves use the same narrow backing path, use the DMA
control. All timings span the modeled cut from post-statistic
landing through the gradient result; the study preserves the
prior computation and does not model elapsed forward-to-backward
time or full-device utilization.

## Reproduction

From the [input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/gradient-result-port-20261220):

```sh
python3 scripts/gradient_result_port.py --output /tmp/gradient-result-port.json
```

[Hosted run 50565355511](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50565355511)
produced [result.json](result.json). The baseline completion digests are
in the [streamed-landing archive](../2026-12-20-gradient-streamed-landing/result.json).
