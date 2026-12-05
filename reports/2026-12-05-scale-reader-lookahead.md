# Finite packet lookahead in a once-through source reader

Two concurrently gathered packets eliminate most overhead of the earlier
packet-at-time cold reader. This applies to inline, planar and fixed-swizzled
scale layouts. A small reader buffer is therefore a required strong comparator
before crediting a layout change with higher sustained read bandwidth.
[All controls and independent checks](statistics/2026-12-05-scale-cohort-reader/README.md)
are retained; the result is a declared microcontract, not target timing/energy.

## Same source words, explicit finite gathering

The proposed format is unchanged:128 channel-contiguous INT8 values in64
16-bit words plus one scale word,128 independently read banks and an aggregate
128-word read bus per phase. The entire source is committed before reading.
This is not an experiment with a concurrent writer, quantizer or matrix unit.
Packets scan adjacent cells once through the source allocation. They do not
execute actual im2col-window or Winograd request order, repeated window reads,
window-wide scale reconciliation or coefficient generation. Equal service in
this control therefore does not prove equal convolution-feeder throughput.

Each packet contains two adjacent source cells; the final odd cell uses no
physical reads for its virtual zero partner. A slot reserves130 words,260 bytes.
The reader admits up to1/2/4/8 packets. It reads oldest packets first, using at
most one word per bank per phase. A completed packet retires in order, at most
one per phase, using only previous-phase reads. Packet ownership, finite slot
capacity and exact word coverage are independently checked.

For288 source cells,144 packets, cold scales and identical18720 source-word
reads:

| Scale layout | One slot: phases | Two slots: phases | Four/eight slots: phases |
|---|---:|---:|---:|
| Inline | 289 | 148 | 148 |
| Planar | 289 | 148 | 148 |
| Fixed swizzle | 289 | 148 | 148 |

The count includes one final retirement phase. Two slots reserve520 bytes,
with at most512 bytes of gathered data present in this case; masks, routing,
controller circuitry and physical write ports of that buffer are unpriced.
The declared source read-service lower bound is147 phases, from aggregate
words and maximum per-bank load. The schedule reaches that bound plus final
retirement in this case. This does not prove a whole-device optimum.

With cached scales, the same source gives146 phases for inline and145 for
planar/swizzled at two slots, rather than the nearly twofold isolated-packet
contrast. Those diagnostics still omit scale prefetch/cache service. Cold
scale traffic is not zero, but small per-packet overhead need not cause a
separate mostly empty phase for every packet. Conversely, first-packet latency
and sustained service are different quantities.

## Regression and interpretation

All192 combinations of the eight previous cohort/tail counts, three layouts,
two metadata states and four queue capacities remain. Before execution, the
producer re-executes all2784 archived isolated pair records unchanged. The
separate auditor checks the new13285 phases and1428804 read words, complete
case coverage and hash-bound parent evidence. Fifty-one affected tests pass.
Source29b4fbb0 is clean and public; no neural tensor values or output arithmetic
are changed or checked by these word-tag experiments.

The [earlier isolated layout comparisons](2026-12-05-scale-memory-layout.md)
remain correct for their stated contracts, but their per-packet phase difference
is not an unavoidable throughput penalty. Likewise, strong channel order/cache
already removed a large apparent F2 source-read advantage in the
[finite-feeder study](2026-12-05-finite-window-feeder.md).

Neither known buffering nor fixed scale permutation is selected as a novel
standalone optimization. The next comparison must couple actual source
production, finite read/write ports, transform/weight reuse, partial-sum and
result lifetimes. Routing and buffer implementation may change the result;
phase savings here cannot be transferred directly into speed or joules.

```sh
.venv/bin/python scripts/probe_scale_cohort_reader.py \
  --parent reports/statistics/2026-12-05-scale-memory-layout/scale-memory-layout-20261205/report.json.gz \
  --output results/scale-lookahead-replay
.venv/bin/python scripts/audit_scale_cohort_reader.py \
  --source results/scale-lookahead-replay/report.json \
  --output results/scale-lookahead-replay-audit
```

The parent bundle is resolved through its deduplicated capsule map, allowing
reproduction from tracked evidence without model downloads. CPU RSS is a host
resource measurement only; all native evidence and commands are preserved.
