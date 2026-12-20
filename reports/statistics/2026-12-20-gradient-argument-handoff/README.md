# The FC2 argument copy is an earlier handoff for exact retention

[The LTX residual pair](../2026-12-20-ltx-spatial-pair-service/README.md)
showed that first-operand readiness can matter more than completion
of an input burst. This transfer uses the [ConvNeXt forward and late
gradient calendars](../2026-12-20-gradient-streamed-landing/README.md)
with different readers. Exact FC2 consumes the normalized argument
copy. The late gradient still needs the BF16 activation, so its
retention copy must be completed before the source address can retire.

## Matched controls

Rebuild the original capture and the independent GRN input. Reproduce
the unmodified archived schedules, result digests and activation
peaks. Then cap FC2 argument copies at one or two resident 512 B
slots. A slot remains charged from the start of staging until the
last matrix or relay read. Keep the 58,584 B activation arena and
the separate 2 MiB argument and result budgets. Keep the same matrix
and result operations, exact operands and packed lengths, and the same
two forward traversals, one and two ingress slots, and static issue
priorities. For the raw result-SRAM placement use the established
[two-slot local transfer](../2026-12-20-gradient-spill-transport/README.md)
with both directions charged at 16 B/tick on the shared result port.
Preserve the exact late gradient barrier and all late operand reads.

| Retention source | Earliest retention read | Physical service |
| --- | --- | --- |
| Original source slot | After the matrix issue | Local 512 B read |
| Original source slot | After complete FC2 argument staging | Local 512 B read |
| FC2 argument slot | After the matrix issue | 512 B read plus 512 B store through the argument port |
| FC2 argument slot | After complete FC2 argument staging | 512 B read plus 512 B store through the argument port |

The last two routes keep a separate 512 B relay stage and charge both
its writes and reads on the modeled argument path. It routes the
already staged BF16 packet to exactly the same retention encoder or
spill destination. The source slot retires only after that destination
is ready. Commit order keeps the original packed slab and live-data
inventory valid. No independent new port, advance notice of the
gradient, or extra matrix product is assumed. The implementation
would require the argument SRAM to expose the stored packet to the
retention path as well as to the matrix. Credit audits check
every declared argument lease, byte count and service interval.

## Completion through the gradient result

Both captures give the same minima. Each cell reports the best
finish in model ticks over the static route menu.

| Result B/tick | DMA B/tick | FC2 slots | Source after issue | Source after capture | Relay after issue | Relay after capture |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 1 | 21,696 | 21,696 | 21,700 | 21,696 |
| 32 | 4 | 2 | 21,632 | 21,632 | 21,672 | 21,632 |
| 32 | 8 | 1 | 21,510 | 21,510 | 21,534 | 21,510 |
| 32 | 8 | 2 | 21,446 | 21,446 | 21,510 | 21,446 |
| 256 | 4 or 8 | 1 | 8,362 | 8,288 | 8,120 | 7,808 |
| 256 | 4 or 8 | 2 | 8,282 | 8,192 | 8,120 | 7,712 |

The best path at wide result service holds raw data in result
SRAM, with two FC2 slots. The first copied argument completes
at tick 130 and the first issue at 258 in all four winning
calendars. Their difference leaves an opportunity for source
retention while FC2 waits. Keeping the original local read
and changing its dependency saves 90 ticks. Using the paid
argument relay while keeping the late dependency saves 162.
Combining them saves 570 (6.88%). This improves on the 8,094
ticks of the earlier shared-result witness at the same local
bridge rate. The forward boundary shifts from 4,812 to 4,242.
The late gradient phase still needs 3,470 ticks. Thus the
measured effect is entirely before the gradient becomes available.
The best relay shifts 480 ticks off the local port, adds 120
ticks to the argument port, and leaves matrix issue and result
traffic unchanged.

At 32 B/tick the best static packed or backing control already
completes at the same time as the early relay. A relay which
waits for the issue can even consume enough argument credit
to finish later. Removing original local reads has no
throughput value there under the tested precedence and result
service. This provides a counterexample to selecting the
routing path from bytes saved on a single port.

Use the end of the actual reader's access to place a retention
decision. When that reader is an argument staging operation,
the useful implementation is a readable short-lived argument
slot and a charged exact relay. It is conditional on the
physical address path, independent argument and result service
as modeled, and available active slots. Model ticks and
port workloads do not determine accelerator timing or
end-to-end training speed.

## Reproduction

[Recorded calendars and byte inventories](result.json.gz)
from [hosted CPU replay 50603433096](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50603433096).
Tested source snapshot `snapshot/gradient-argument-handoff-20261220`.

```sh
python3 scripts/gradient_argument_handoff.py --output /tmp/gradient-argument-handoff.json
```
