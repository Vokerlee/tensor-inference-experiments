# Selective probability precision under a joint value-product budget

The [fixed-format attention replay](../2026-12-16-attention-pivot-rounding/README.md)
found that four-bit probability preparation often passed exact
replay while its pre-product certificate remained conservative.
This experiment selects a format per key tile. It uses the same
48 saved DINOv3 query rows from one image at two resolutions.
The FP32 probability operand is either kept exactly or rounded
to an unsigned four-bit or eight-bit tile grid with a
power-of-two step. The captured values and softmax outputs are
otherwise unchanged. Nearest-even and natural-order prefix
rounding are evaluated as separate encoders.

The budget limits the absolute error of each of the 64 coordinates
of the value product. It is the same input-derived allowance
\((\sum_i p_i)\max_{ij}|v_{ij}|/k\). The objective is the number
of logical probability payload bits saved from the preserved
FP32 operand. Scale metadata, physical packing, matrix issue
counts, padding and observer service are outside that bit count.
The K64 and K256 sizes are quantizer block sizes.

## What the choices use

- **Causal tile rule** tries the lowest available width first.
  It keeps the cumulative signed output interval within tolerance
  and can finish with unchanged FP32 tiles if needed. The tested
  rule assumes the common row budget and current tile summaries
  are available. It uses no future tile residuals.
- **Joint symmetric bound** optimizes the widths across the whole
  row, charging the worst absolute interval endpoint of each
  tile in each coordinate.
- **Joint signed bound** optimizes with separate sums for the
  lower and upper endpoints. It can credit cancellation that is
  certified by the signs of both intervals.
- **Exact oracle** uses the actual signed error of each tile
  product. It estimates the best achievable storage choice under
  the model and requires products unavailable to a pre-product
  controller.

Both joint interval searches assume the summaries for every
candidate tile are available before commitment. A suffix bound
uses the least possible contribution of each remaining tile to
each constraint. The independent audit instead enumerates two
half-menus and intersects feasible second halves using indexed
bitsets. Every reported accepted plan also passes exact replay.

## Selective four-bit coverage

Each row counts key positions across the same captured queries.
The denominator is 30,960. Every count within a row uses the same
encoder, input budget and format menu of four bits or unchanged
FP32.

| Tile | Encoder | \(k\) | Causal rule | Joint symmetric | Joint signed | Exact oracle |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Nearest-even | 64 | 22,369 | 24,432 | 24,555 | 30,320 |
| 64 | Prefix | 64 | 20,006 | 22,827 | 22,827 | 30,640 |
| 64 | Nearest-even | 128 | 18,795 | 21,227 | 21,227 | 28,907 |
| 64 | Prefix | 128 | 17,436 | 20,070 | 20,070 | 29,419 |
| 256 | Nearest-even | 64 | 17,392 | 17,648 | 17,648 | 25,328 |
| 256 | Prefix | 64 | 17,136 | 17,136 | 17,136 | 27,120 |

For nearest-even with K64 and \(k=64\), the causal rule admits
72.3% of positions, the joint signed bound 79.3%, and the
exact oracle 97.9%. Joint planning on the same certificate
saves more payload than the causal rule in nine of 48 rows.
Retaining signs adds 123 positions over the symmetric joint
bound in this setting. The major gain comes from choosing
individual tiles while enforcing a joint allowance. Much of the
remaining gap is between the joint enclosure and realized
errors. Natural-order prefix rounding admits more positions
under its exact oracle and fewer under its interval guarantees
at K64 and \(k=64\).

For K256 at \(k=64\), allowing eight-bit intermediate
precision with nearest-even changes the joint signed solution
to 16,112 positions at four bits and 12,800 at eight bits,
leaving 2,048 unchanged. The exact oracle uses 25,072 at four
bits and 5,888 at eight bits, with no unchanged positions.
The optimization objective is logical payload, so a better
plan can trade some four-bit positions for more eight-bit ones.

A finite guard witness shows that removing a narrow tile need
not preserve feasibility. Two tiles with identical probability
values have rounding error mass \(-4/64\) each. Their constant
values are \(+1\) and \(-1\), so the output errors are \(-4/64\)
and \(+4/64\). Each narrow tile alone fails tolerance \(1/64\),
while the two together pass even with exact interval
certification. The exact oracle also finds nonmonotone masks
in the captured replay. An irrevocable policy cannot assume
such compensation before the relevant suffix information is
available.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49830248329)
checks 576 budgets from 192 row settings, verifies every selected
mask, and independently certifies every joint optimum.
The [archive index](index.json) binds the captures and result
records. The coverage is for local attention output, without
a measured accelerator, task-level error or energy claim.
