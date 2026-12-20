# The first normalized SANA row after a partial halo return

The [addressed halo replay](../2026-12-20-glu-halo-ports/README.md)
timed a reader that started after a projection stripe finished. This
comparison adds the first two relevant vector dependencies after the
producer, with the same stripe order, pin counts and addresses.

The [archived SANA block source](../2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py)
returns the rounded gated residual. In the following block, the first
LayerNorm uses the channel dimension of a spatial row. Its additive
join is legal per N128 panel. Normalization of even one panel needs
the row's complete statistics. This experiment uses the block path
without an intervening optional ControlNet addition. The next block
also needs the original residual on its skip branch. The layout then
cannot destroy it merely because normalization has read it.

## Matched numerical and timing model

The numerical check uses the earlier [native residual operands](../2026-12-20-sana-residual-bank-last-read/README.md)
from eight invocations. It rounds both the gate product and the sum to
BF16. The modeled normalization uses a specified panel reduction in
FP32 (sum and sum of squares, numeric panel order, epsilon 1e-6).
Both implementations apply the same arithmetic and cast the output
to BF16. Compare an early panelwise reduction and its late
full-row reference for equality across 128 rows and 147,456 output
values. These checks preserve the archived join contract. They do
not reproduce the native kernel's LayerNorm reduction, subsequent
modulation, attention or end-to-end network output.

The full addressed simulation preserves the two-bank RES profile
and tests one or two banks in ARG. It charges the residual skip load,
staging, resident gate, FP32 return read, BF16 residual write and scalar
statistics state. The original FP32 output address can host that later
BF16 residual under its exact last-read rule. The normalized staging
is separate. The original residual is written to backing for the
next skip, rather than overwritten after the normalization read.
A full-plane materialized control writes each BF16 residual to backing
and reads it for normalization. Its finite RAW cache loses the
reserved lines for the skip, gate, output staging and (when used)
statistics. Both recorded replacement policies are rerun at that size.
It gives both the optimistic inter-stage traffic overlap and the
serial accounting with the reduced-cache cost. These are control
scenarios, not a reconstruction of actual bank transactions for
materialization.

1. **Row** starts the join after the projection stripe, accumulating
   statistics in registers for each complete row.
2. **First-row priority** starts the first row as soon as its final
   panel appears, with the same ports. It follows the row schedule
   for the other rows in that stripe.
3. **Early panels** join on each final projection panel's return.
   Once every residual panel is complete, it reads them to form
   statistics and then emits the normalized row.
4. **Fused statistics** updates two packed FP32 row statistics while
   joining each panel. Its ready row avoids the extra statistics
   traversal but pays addressed reads and writes to the accumulator
   state in ARG.

The subsequent user-visible boundary in the model is the normalized
row, after all of its panels are placed for the next stage. This is
a stronger dependency than first residual or first normalized panel.
The compared downstream contracts do not include the following QKV
or attention calendar.

## Completion through the modeled next LayerNorm

| ARG banks (RES fixed at 2) | Producer | Earliest first complete normalized row | Completion with that policy | Fastest completion | First row with fastest policy |
|---:|---|---:|---:|---:|---:|
| 1 | Recompute | 931,778 | 2,898,920 | 2,871,677 | 945,818 |
| 1 | Direct | 933,314 | 2,870,788 | 2,843,545 | 947,354 |
| 2 | Recompute | 931,778 | 2,898,920 | 2,871,677 | 945,818 |
| 2 | Direct | 931,778 | 2,866,180 | 2,838,937 | 945,818 |

The earliest full row uses first-row priority in all four cases.
Early panels give the fastest final result. For recompute they
produce the first residual at 920,121, which is 11,528 model ticks
before first-row priority, yet the complete first normalized row
arrives 14,040 ticks later. Fused statistics moves it further back
to 953,898. It costs an extra 2,816 B of packed ARG state and a paid
read/write path. This makes first residual a false proxy for useful
early output in this graph. Changing only the final BF16 residual
panel while holding the first fixed changes the modeled normalized
first panel in all 128 numerical controls.

The direct producer still misses the best first-row deadline by
1,536 ticks on one ARG bank; only recompute meets that deadline.
On two ARG banks it matches the deadline and saves 32,740 final
ticks within the same first-row policy. The materialized panel
schedule has its first normalized row at 2,123,072. Its faster
full-plane final policy uses fused statistics and finishes at
2,683,032 in the serial cache-traffic accounting, while its first
row arrives at 2,146,581. These figures explain the two constraints
that a compiler must check before choosing a placement.

## Independent normalization support

Reapply the dependency decision to the archived
[SDXL GroupNorm → Conv2 lowering](../2026-12-20-sdxl-groupnorm-k-dependency/README.md).
Each GroupNorm group needs all spatial positions of its channels.
A complete spatial row with every channel cannot release a group
on its own. Conversely, once the first N128 panel is available over
the entire 256-channel spatial plane, the ready ordered Conv2
prefix is nine K128 tiles for channel-first ordering and one for
spatial-first ordering. Both counts reproduce the independent map.
For 128 channels the first globally available producer panel
covers all groups and both orders release all nine K128 tiles.
This comparison checks the formal support of the early boundary.
It does not transfer SANA service rates or claim a native SDXL
wall-clock gain.

## Reproduction

[Hosted replay 50651996814](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50651996814)
uses [snapshot/glu-normalized-first-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/0d001d326ffc2d29f00745e9f489e515b849994c).
[The result ledger](result.json) preserves both building-block
profiles, exact checks, the SDXL support controls and priced cache
comparisons.

```sh
python3 scripts/glu_normalized_receiver.py \
    --parent reports/statistics/2026-12-20-glu-halo-layout/result.json.gz \
    --arg-banks 1 --output /tmp/glu-normalized.json
```
