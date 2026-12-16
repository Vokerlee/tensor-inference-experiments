# Encoding before and after the operand store of a learned GEMM

The experiment uses the [learned ConvNeXt V2 panel and its receiving certificate](../2026-12-16-block-energy-dual/README.md).
The learned weight and bias panel has 128 output columns and a
reduction dimension of 768. The experiment rounds 48 captured activation
rows to BF16. A diagnostic RMS receiver acts on all 128 output coordinates.
The numerical reference uses the captured weights and bias with
exact dyadic arithmetic. The same three K256 source blocks are
available to all paths. At receiving tolerance 1/64, the uniform
power certificate admits 112 of 336 nonempty INT8 masks. Independent
replay confirms all 336 realized passes. A fixed rule chooses the
most narrowed blocks among certified masks, using the smallest mask
on ties and a wide fallback. There are 6 rows with zero selected
blocks, 24 with one, and 18 with two. The timed model takes three
four-row cohorts from that order. The cohorts are controls for
different narrowing opportunities within the same capture.

## What the two placements pay

- **Early** scans all three blocks, waits for the receiving decision,
  then converts the selected blocks before committing the prepared
  representation. Its prepared write and read each move 256 bytes
  for a selected block and 512 for a wide block.
- **Late** can prepare the wide data while the observer runs. It
  waits for the same decision before preparing the operand for issue.
  The prepared store writes and reads 512 bytes per block. A
  selected block is converted after that read.
- **Wide** bypasses the scan, decision and converter. It issues both
  K128 pieces of each K256 block.

Each raw entry is 1,536 bytes and holds until the observer and all
prepared writes finish. Both placements reserve two prepared slots
of 1,536 bytes each. A prepared slot becomes free after its last
read. Early conserves payload bytes within each slot. All observed
paths pay for a separate scan on the raw read port and a copy of
every raw block. The modeled observer covers the row-level
certificate, including accounting for candidate rounding and
projections. Its service cost is swept at 8, 24 and 96 ticks after
the scan. These are assumed observer times. The schedule uses the
archived decisions and supplies no hardware implementation or
measured cost for the observer. Scale and mask information are
treated as common sideband state with no separate bandwidth charge.

The raw read port serializes each row's scan and copies before the
next row's scan. A single scratch copy slot remains held through
prepared write. Read and write service of the prepared store are
separate, at either 128 or 512 bytes per tick. Both placements issue
one K256 operand for each selected block, two K128 operands for each
wide block, and charge a 256-byte LHS transfer for each issue. Each
matrix issue produces a 512-byte FP32 partial on the local result
path. Reduction, RMS and final return are priced in the event
model. This pricing describes resource use rather than the
floating-point reduction order of an implemented device.

## Traffic and throughput can favor different placements

Across 72 matched comparisons, early loses to late in 64 and
ties in eight. All comparisons are resolved by independently
verified lower and upper bounds. Late also beats the wide
bypass in 16 of 72 comparisons, ties in 20, and loses in 36.
Early beats wide in four, ties in 12, and loses in 56.

The high cohort selects two of three blocks on each of four rows.
Early writes 4,096 bytes and reads 4,096 bytes in the prepared
store. Late moves 6,144 bytes in each direction. Both issue 16
matrix operations per four rows instead of the wide path's 24
and send the same LHS and FP32 traffic. With the 512-byte port
and FFFFR calendar the achieved periods are as follows. In these
examples every period meets its lower bound.

| Raw slots | Observer ticks | Early period | Late period | Wide period |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 112 | 64 | 96 |
| 1 | 24 | 176 | 120 | 96 |
| 2 | 8 | 80 | 64 | 96 |
| 2 | 24 | 144 | 96 | 96 |
| 2 | 96 | 432 | 384 | 96 |

With one raw entry and a 24-tick observer, the early period of
176 matches the source lease floor. Each row needs three ticks
to enter the raw slot, three to scan, 24 to decide, and 14 for
three copies, two encodings and three writes into the prepared
store. The late path overlaps its six copy and write ticks with
the observer and reaches 120. At two raw entries, waits persist
because the next scan cannot pass the previous row's copies in
the declared raw port order. The observed slowdown is therefore
conditional on both the decision location and the resource order.
Additional ports or a different legal scan and copy order can
change it while preserving the numerical certificate.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49819138734)
checks exact receiving errors and the recorded admission on all
336 masks, plus 84 event graphs, 168 repeated schedules, 39,504
dependency inequalities, and the per-boundary payload ledger.
The [archive index](index.json) binds the source, inputs and logs.
These are modeled periods for a captured panel and an imposed
receiver. Physical runtime, energy and model-task accuracy were
outside the experiment.
