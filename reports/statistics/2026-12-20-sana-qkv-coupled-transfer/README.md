# Coupled result and argument ports for exact SANA QKV input

The [addressed ConvNeXt bridge](../2026-12-20-gradient-addressed-bridge/README.md)
wins in a wide-result profile with slow backing and a fixed late
gradient reader. This experiment transfers the joint endpoint
reservation to an inference graph. SANA retains its original
residual for the skip while later QKV weight groups consume the
normalized BF16 rows. The [SANA serialized certificate](../2026-12-20-result-sram-mandatory-work/README.md)
left the wide DMA and wide bridge profile unresolved before
scheduling.

## Matched alternatives

Rebuild every retained and backed layout in the
[one-tile reversing QKV menu](../2026-12-20-sana-qkv-lease-reuse/README.md).
Verify every archived completion digest, first row-zero output
and final export time before introducing endpoint reservations.
Retain the six-panel weight group, protected progressive weight
requests, carried BF16 argument tile and FP32 accumulation order.
Keep the same normalized values, all Q/K/V outputs and the raw
skip export. The unchanged Q/K normalization suffix follows the
full QKV projection.

The result path reserves the normalization-output port and
result SRAM together on each normalized row store. A later
resident load reserves the result port and the argument port
together. Both operations also occupy the bidirectional move
lane. The DMA path uses the same normalization-output port for
normalized stores and the same argument port for backed loads.
The existing bounded producer credits retain each row until
its store is complete. Native QKV weight loads, RHS programming
and LHS issue also acquire the argument port where they access
it. Space for weights and the working tile is disjoint. Both
the retained and backed parts of a mixed tile go directly to
their final nonoverlapping argument ranges.

The addressed model uses full-width banks and excludes native
argument accesses for the duration of a burst to that domain.
A transfer is limited by the slowest acquired endpoint and
the move or DMA link. Retained rows occupy a contiguous result
range beyond the existing conservative result reservation.
The audit checks initialization before each read, address
bounds, weight overwrite after the last program, the LHS
overwrite barrier and exact byte counts. An interface with
independent per-bank activity or unrelated traffic may have
different service. The study considers the two existing DMA
profiles and two effective local bridge widths.

For each declared schedule family, bound the two endpoints
using a dependency chain and compulsory work on every
reserved port. For row zero, use the union of ancestors of
its QKV writes and count each ancestor once per port. Sum
phase bounds only at the mandatory norm-to-QKV fence. Rank
the attained schedules separately for full export and for
full export while preserving the backed row-zero and raw
skip deadlines. The measured timings cover this finite menu.

## Completion through the Q/K suffix

All values are model ticks. Row-zero and raw-export differences
compare the fastest retained and backed witnesses, with a
positive number denoting a later retained result.

| DMA B/tick | Bridge B/tick | Backed final | Retained final | Retained final with both deadlines | Row-zero difference | Raw-export difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 64 | 2,855,035 | 2,852,695 | 2,852,695 | −2,340 | −936 |
| 32 | 256 | 2,855,035 | 2,847,618 | 2,851,642 | −7,516 | +28,800 |
| 256 | 64 | 1,243,549 | 1,313,653 | — | +70,104 | +65,868 |
| 256 | 256 | 1,243,549 | 1,249,373 | — | +5,193 | −2,856 |

When the older raw residual's reader has its own deadline,
the wide-bridge, narrow-DMA saving contracts from 7,417 to
3,393 ticks. The protected schedule retains 13 normalized
rows and uses 2,095,360 B of result SRAM. In the wide-DMA,
wide-bridge profile the fastest backed schedule uses 333,312 B
of result space, while the retained route uses 2,095,872 B.
The argument reservation is 2,064,384 B in both. Even the
fastest row-zero retained candidate in that profile reaches
1,052,262 against the backed 1,047,069. The compulsory-work
intervals still overlap. The result is a decision inside the
replayed menu, with separate bounds for both deadlines.

At wide DMA and a 64 B/tick bridge, 69,051 of the 70,104 extra
ticks precede the normalization fence. At a 256 B/tick bridge
the best wide-DMA retained placement can instead be compared
with backing at exactly the same upstream order and quota.
Both raw exports finish at 492,468 and both normalization
fences at 495,643. The retained route then takes 4,956 more
ticks to row zero and 5,587 more through the suffix. This
separates slow publication of the retained input from a
schedule downstream of an identical publication time.

The [banked feeder](../2026-12-20-sana-qkv-feeder-banks/README.md)
provides another exact static architecture control. Under
its addressed unified-bank path at DMA 32 B/tick and 2 MiB,
the DMA-to-vector stream achieves 2,829,814 ticks. It changes
the feeder/residual path itself and prices it through its own
bank schedule. It is the stronger published application
candidate at narrow DMA. The current comparison isolates the
ordinary backed-versus-retained placement under the common
endpoint contract. It does not show an advantage over that
streaming feeder.

## Reproduction

```sh
python3 scripts/sana_qkv_coupled_transfer.py --ports wide --bridge 256 --output result.json
```

Repeat with `--bridge 64` and with `--ports narrow`.
[Results](result.json.gz) include phase workloads, old calendar
checksums, deadlines and the associated address budgets.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50615856961)
used source snapshot `snapshot/sana-qkv-coupled-transfer-20261220`.
