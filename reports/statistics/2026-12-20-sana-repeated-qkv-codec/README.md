# Does an exact retained codec pay for repeated SANA QKV reads?

A [single-read LTX skip](../2026-12-20-ltx-skip-prefix-interval/README.md)
cannot amortize writing a packed record after the decision. Here
one normalized SANA row is read repeatedly by different QKV
weight groups. Start with the [banked retention comparison](../2026-12-20-sana-retained-qkv/README.md),
but use the stronger [published static lease schedules](../2026-12-20-sana-qkv-lease-reuse/README.md)
so that avoiding a reload competes with reading a narrower record.

## Exact payload and modeled contract

Reconstruct twelve post-residual rows from four saved invocations
with the same finite normalization and dyadic modulation fixture
as the [statistic-rematerialization replay](../2026-12-20-sana-qkv-stat-rematerialization/README.md).
The native next-block modulation is absent. Encode each 128-lane
chunk with the existing reversible BF16 exponent codec. Include
two length bytes per chunk, a row tag and 32 B row alignment.
Check original 16-bit words through five independent decodes
per row. Raw BF16 is the exact fallback. The largest observed
aligned record is used as a uniform stride in the timing replay.
It is a fixed fixture envelope, without a claim about all live
rows or online storage qualification. The modeled data stay
bitwise exact through all Q/K/V readers because the decode
precedes the original BF16 K order.

Maintain the 2 MiB result and argument budgets, raw residual
branch, Q/K suffix, projection outputs, operand tile capacity
and original weight group order. Reserve two dense row
equivalents for transient encoding and decoding. Encode once
after normalization, store the compact record in the local
arena or backing, and decode it for every physical read
that still occurs after argument reuse. The local-only
variant keeps backing rows raw. The all-rows variant also
tries leaving the local arena unused. Neither changes the
matrix operand format, issue count or RHS stream.

The decoder streams into the existing dense argument tile.
It holds the consumed source port and the vector unit for the
declared service, with no full encoded tile replica. Charge
a nine-tick per-row encode or decode, one tick per 128-element
segment. The streaming price uses the maximum of packed source
read, dense argument write and decoding time, modeling overlap
within a tile fetch. The serial price sums those services.
Both use the same one-row scratch allowance. The zero-cost
variant charges the packed transport with the same placement.
An additional zero-cost half-width payload is only a comparison
of service sensitivity. It does not have a bit-exact codec or a
quantization certificate.

For each port profile and upstream layout, freeze its strongest
published exact raw lease witness that reaches the archived
first-complete-row deadline. If no witness reaches it, use the
fastest raw plan in that layout and still test whether encoding
lets it catch up. Reproduce the archived schedules and digests
before changing stored bytes. Keep quota, RHS grouping and QKV
order while comparing with the best raw schedule across the
archived menu. This isolates the storage change. Arbitrary
codec-aware tilings and device implementation remain outside
the replay.

The fallback sensitivity also forces every eighth or every
second row to stay raw after encoding. These rates are
controlled stress profiles. The twelve checked rows all fit
the compact stride. The original slot reservation stays in
place, but a failed record goes to the existing raw-width
backing space and its local slot stays unused. Encoding work
still runs on failures. A 128 B bitmap records which of the
1,024 rows fit. Charge one write and one read of the bitmap
before QKV and keep a copy in its argument workspace. The
decoder fetches the actual compact or raw size of each row.

One mixed profile can shift load from the vector decoder
back to the raw DMA path. To isolate that effect, compare
the same two periodic masks with fixed format choices made
before execution. This skips encoding on the rows designated
raw and removes the dynamic bitmap. Also retime raw BF16 with
the same subset of locally held rows whenever it fits, reducing
the prefix extent otherwise. Give the raw path partial
retention in 128-row increments up to its capacity. Use
the strongest raw layout for that pressure test at each
port rate. A static alternating pattern can demonstrate a
benefit from choosing placement and format together. It
does not demonstrate a need to observe activation values.

## Results

All twelve normalized rows decode exactly on all five checks.
Their aligned sizes range from 1,728 to 1,792 B versus 2,304 B
raw. The timing fixture uses 1,792 B for every compact row.

### Narrow DMA, 32 B/tick

The best retimed raw-BF16 control completes at 2,805,776 ticks.
The unchanged cohort layout with the full streaming codec reaches
2,721,847 ticks, saving 83,929 (2.99%). Row zero completes at
2,102,199, ahead of the same raw comparison's 2,173,840. Both
plans fit the original 2 MiB result arena. The reservation rises
from 2,095,360 to 2,096,896 B. Packing only the locally retained
rows completes at 2,791,377 ticks. The serial codec control takes
2,802,381, leaving just 3,395 ticks. The modeled gains therefore
depend on how transfers and decode service overlap.

| Streamed, all rows attempted | Raw fallbacks | Final ticks | Saving against retimed raw |
|---|---:|---:|---:|
| Compact stride throughout | 0 | 2,721,847 | 83,929 |
| Every eighth row raw | 128 | 2,735,061 | 70,715 |
| Every second row raw | 512 | 2,785,401 | 20,375 |

Changing the codec does not make the complete-K layout win.
Even its zero-price, half-width tested route has a compulsory
service lower bound of 2,861,299 ticks, above the feasible raw
cohort result of 2,805,776. This bound concerns that route's
remaining inventory, not every possible QKV tiling.

### Wide DMA, 256 B/tick

Uniform compact storage with paid encoding does not beat the
strong raw alternative. The initial advantage of alternating
fallbacks disappears after retiming raw placement. A third
comparison mixes exact storage formats by a compile-time mask.

| Wide complete-K schedule | Local rows | Reserved result B | Row zero | Final ticks |
|---|---:|---:|---:|---:|
| Published raw winner | 0 | 333,312 | 1,022,004 | 1,218,484 |
| Retimed raw with the same alternating local rows | 491 | 1,464,576 | 1,012,394 | 1,206,759 |
| Attempt every row with alternating raw fallbacks | 491 | 2,096,000 | 1,014,465 | 1,208,830 |
| Encode only the fixed alternating compact rows | 491 | 2,095,872 | 998,922 | 1,193,287 |

The compile-time mixed plan gains 13,472 ticks over the
retimed raw control at the cost of 631,296 B more reserved
within the same allowed arena. Skipping unsuccessful encode
attempts and splitting the load between a local compact path
and raw backing changes the calendar. No activation-dependent
selection is needed to attain this fixture result.
A real deployment would need data-dependent fallback and
valid codec timing. The forced patterns measure sensitivity
to that cost, not which SANA rows are compressible in service.

The zero-price replay need not select the same dispatch as
the priced replay. For example, narrow streaming completes
before the tested zero-price schedule at the same payload.
The compulsory resource floors and the witnessed schedules
are recorded separately. No absolute optimum or hardware
execution time follows from the dispatch comparison.

## Reproduction

The [two hosted jobs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50660647496)
used Python 3.12.16 and
[snapshot/sana-repeated-qkv-codec-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/8d29d687c0217aaa66eebcc78f496401d1ba154b).
The [result ledger](result.json.gz) includes row fixtures,
parent hashes, matched raw timings, transport and matrix
inventories, resource floors and feasible completions.

```sh
python3 scripts/check_sana_repeated_qkv_codec.py --ports narrow --output /tmp/sana-qkv-codec.json
```
