# Which transfers do freed result addresses replace?

[The SANA format control](../2026-12-20-route-order-repair/README.md)
showed that shortening projection feedback saved 506,880 B in its
result reservation. Most of the observed tick gain came from lending
that capacity to the normalized rows used by QKV. This experiment
asks which transfers can be eliminated, and whether that inventory
alone can justify a smaller memory budget. The
[forecast and controls](protocol.md) were frozen in the
[input revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/retention-address-forecast-20261220)
before the new SANA calendars ran.

## SANA compound lifetime

Fix the prior INT8 pattern and its codec costs. Every QKV wave here
reads its rows once in each of five weight groups. One normalized
row occupies 2,304 B. The first 128 logical rows can release their
slots after the first QKV wave. The second projection cohort then
uses those slots for new normalized rows. An extra slot below that
boundary can hold one row in each wave. Above the boundary it
holds one additional row in the later wave. It replaces that
row's backing write and five reads per lifetime. The existing
early-QKV and raw-residual targets are 900,000 and 1,324,536 ticks.

| Physical row slots | Rows served early / late | Backing writes, B | QKV backing reads, B | First QKV | Raw residual | Final |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 127 / 127 | 1,774,080 | 8,870,400 | 823,328 | 1,328,072 | 2,861,099 |
| 128 | 128 / 128 | 1,769,472 | 8,847,360 | 822,520 | 1,326,816 | 2,859,888 |
| 129 | 128 / 129 | 1,767,168 | 8,835,840 | 822,824 | 1,327,120 | 2,859,832 |

The table shows the best tested calendars using early QKV and
slot recycling. The predicted traffic counters match the replay
in all nine cases, including disallowing reuse and deferring all
QKV. Holding early QKV fixed, recycling saves 46,045 to 46,448
ticks relative to the unrecycled calendars. All tested cases
still miss at least one deadline. The deferred alternative has
the best final tick but misses the first-QKV target by more than
1.12 million ticks. The best timed early calendar at 129 rows
completes both early endpoints 304 ticks later than at 128
despite replacing more backing traffic. This is a result of the
tested placement and dispatch, with no claim that the full
feasible frontier worsens as physical capacity grows. A planner
allowed to ignore the extra slot can still use the 128-row layout.

## SDXL transfer across a normalization fence

For two [previously archived SDXL shortcut shapes](../2026-12-20-sdxl-shared-bridge-window/README.md),
hold the number of early projections and their format and
matrix order fixed. With true local persistence, every retained
projected byte displaces one spill byte and one reload byte.
Moving those addresses to backing space through the same shared
DMA adds one write and one read per retained byte. The forecast
is therefore zero net reduction on that port. The evidence
matches for 64 and 80 paired layouts. Identical total DMA service
permits both speedups and slowdowns within those pairs. The
earliest restore and the deferred restore have different windows
relative to main-path reads.

At 32 MiB persistent allowance the best tested pooled static
plans with paid bridge finish in 168,931,328 and 219,111,424 model
ticks. Their ideal local counterparts finish in 168,595,456 and
218,808,320 ticks. The paid plans still use the full allowance
and may benefit from the changed readiness order. The traffic
forecast gives no basis for adding a dedicated reader or disabling
all retention. This is a cross-check on a different dependency
structure using known outcomes. Only the new SANA cuts were
scheduled after the rule was frozen.

## Design decision and reproduction

Use consumer lifetimes to identify addresses eligible for
reuse, and count the exact transfers they replace at each port.
Run a timing check at every required output before lowering the
memory capacity. A bridge on the same port can leave service
unchanged even when the addresses are useful. These results
support compiler-managed placement under known lifetimes. They
leave an online policy, end-to-end accuracy, chip timing and
energy outside the demonstrated result.

[Hosted CPU run 50634624402](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50634624402)
produced [result.json](result.json).

```sh
python3 scripts/retention_address_forecast.py --output /tmp/retention-address-forecast.json
```
