# What advances the first output in the SDXL streaming route?

The [banked SDXL GroupNorm replay](../2026-12-20-sdxl-groupnorm-stream/README.md)
finds that fusion advances the first output by 11,400 model ticks at
32 B/tick DMA. It saves 9,280 argument service ticks. The reported first
output also depends on the order in which the graph uses shared resources.
This replay checks whether reduced service alone can explain the change.

Use the protected chunked schedule with two or four outstanding Conv1
producer tiles. Rebuild the fused route with the exact same checkpoint,
shortcut policy and physical gather as that chunked schedule. Check
the parent completion hashes, deadline markers and resource service.
Retiming every task in original resource order must reproduce both
complete schedules. Tasks with zero service consume no port time.
Their dependency edges still remain.

Remove the duration of the temporary raw store and its later read in
the chunked schedule. Keep the tasks and all dependencies, including the
scratch releases, and freeze the order on every resource. This ideal
control isolates the time value of the argument service in that schedule.
It still represents an intermediate raw state and grants those transfers
for free. Its times are model counterfactuals.

For a separate feasible-route test, match surviving tasks by kind and
occurrence. Match the fused transpose and activation to the original
activation for the same chunk. Project the saved order onto those tasks.
Keep the actual fused graph, including its statistics releases and
scratch dependencies. A cycle of real graph edges and projected order
edges is a certificate that the projected schedule cannot run. In
hybrid checks, take one resource sequence from the selected fused
schedule and keep the other projected sequences, and do the reverse.
These checks compare specific orders from the two calendars.

## Results

All times are model ticks. The two-tail results are below. The four-tail
case adds 490,432 ticks to each table entry and has the same differences.
Both execution orders use one resident FP32 prefix. The same 2 MiB budgets,
source DMA bytes and bank-read accounting apply to all four entries.

| Preparation | Output computation ordered first | First output | Both outputs |
| --- | --- | ---: | ---: |
| Chunked storage | Conv2 | 722,072 | 958,153 |
| Chunked storage | Shortcut | 711,440 | 958,864 |
| Fused | Conv2 | 732,890 | 965,714 |
| Fused | Shortcut | 710,672 | 958,096 |

The fastest tested final schedule within each route gives the published
first-output difference of 11,400 ticks. Changing output order alone
in the chunked route accounts for 10,632 ticks of that comparison.
Fusion then advances the first output by a further 768 ticks within
the shortcut-first plan. With Conv2 first, fusion delays first output
by 10,818 ticks. Fusion makes the final time 768 ticks shorter with
shortcut first and 7,561 ticks longer with Conv2 first. A planner must
cost the representation together with the ordering across the join.

Within the frozen chunked Conv2-first order, zeroing 9,280 argument
service ticks leaves first output unchanged and advances completion
of both outputs by 192 ticks. This is the sensitivity of the chunked
schedule to work removal. It cannot explain the earlier first output
in the selected fused schedule. Projecting the chunked resource
orders onto the real fused Conv2-first route introduces a directed
cycle. Replacing just one changed resource order with its sequence
from the actual fused schedule leaves a cycle. When retaining one
old resource order at a time, keeping just the result-port order is
feasible and delays the actual fused Conv2-first schedule by 4 ticks
and 12 ticks, respectively. Keeping just the old DMA order gives
an eight-operation cycle. The old order places the next source read
after an RHS fetch, while fused scratch ownership makes the fetch
depend indirectly on that source read. These checks cover particular
orders and establish neither the minimum number of order changes nor
the fastest feasible calendar.

This control uses the same archived SDXL cut as the parent. Relative
to the [addressed SANA stream](../2026-12-20-sana-qkv-feeder-banks/README.md),
the SDXL case shows why a cost model needs service, dependency and
output-order information even when backing traffic is unchanged.
Both cases use symbolic schedules. The SDXL test provides no native
output quality or device latency measurement.

## Reproduction

```sh
python3 scripts/sdxl_groupnorm_resource_order.py --output result.json
```

[Results](result.json) preserve the predecessor cycle witnesses and
parent input digests. The [bounded hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50613335229)
uses source snapshot `snapshot/sdxl-groupnorm-resource-order-20261220`.
