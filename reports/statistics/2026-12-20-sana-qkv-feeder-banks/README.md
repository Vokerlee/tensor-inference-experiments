# Addressed banks for the SANA LayerNorm-to-QKV route

The [finite feeder comparison](../2026-12-20-sana-qkv-feeder-threshold/README.md)
found a narrow-DMA advantage even when the arithmetic stayed on the
existing vector resource. Its bank service treated the streaming
staging and matrix operands as abstract ports. This test assigns
addresses and charges SRAM transactions to check that assumption.

## Physical controls

Place the 128-row BF16 LHS tile first, six RHS panels next, and
two four-row staging slots with their mean and reciprocal-standard-
deviation fields at the end. Use the same argument and result budgets
as the preceding replay. Use 32 B words and eight interleaved banks
per bank set. One variant uses a single set for both operands and
staging. A second puts RHS in an independently served set while LHS
and staging still share banks. This represents two possible port
organizations at the same byte capacity. Preserve the 256 B/tick
argument interface and the archived 32 and 256 B/tick DMA rates.

A DMA or result burst reserves the banks it addresses for the whole
nonpreemptive transfer. QKV reads one stripe per issue from its
K128 column of the row-major tile. The RHS programmer reads the
address of the corresponding loaded K128 record. Audit last use
before overwrite of each weight record and the LHS tile, exclusive
use of each bank, and occupancy of both staging slots. The
full-bank reservation is conservative for transfers that touch
different banks on different beats.

Price three reconstruction routes on the existing vector resource.
The staged and forwarded routes load original words and the eight-byte
state for each row into SRAM staging. The staged version reconstructs
each stripe in place, then copies it to the final operand tile. The
forwarded version deposits that stripe directly in the final tile.
Both price the read, four-stage arithmetic and each required write in
serial stripe order. The third route streams the raw DMA directly
to the vector input. It primes the row parameters first, then grants
a path that can pipeline at the slowest of DMA, vector consumption
and destination write. The macro reserves DMA, shared vector service
and destination banks until it drains. This is a proposed routing
capability with bounded stripe-scale state, including the four-stage
pipeline inside the available staging budget. The storage control
writes retained or backed normalized operands directly into the tile
under the same bank organization.

Use all the frozen upstream layouts from the preceding feeder
experiment, the same turn reuse and the same three dispatch
priorities. First reproduce the positive unbanked trace with
its original schedule digest. Find the best matched banked
storage witness and protect its raw-export and row-zero QKV
deadlines. The arithmetic, values, and downstream Q/K work stay
fixed. This is a conservative banked calendar, with no RTL or
new native LayerNorm comparison.

## Results

The table gives final modeled ticks. The same budget and static
storage options are used for each row.

| DMA B/tick | Banks | Result budget | Static storage | Staged | Forwarded from staging | DMA-to-vector stream |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Unified | 631,808 B | 3,455,543 | 3,694,280 | 3,628,040 | 3,437,015 |
| 32 | Unified | 2 MiB | 2,847,565 | 3,108,183 | 3,036,579 | 2,829,814 |
| 32 | Separate RHS | 631,808 B | 3,451,063 | 3,689,800 | 3,623,560 | 3,432,535 |
| 32 | Separate RHS | 2 MiB | 2,843,085 | 3,103,703 | 3,032,099 | 2,825,334 |
| 256 | Unified | 631,808 B | 1,243,549 | 1,548,199 | 1,472,059 | 1,249,977 |
| 256 | Unified | 2 MiB | 1,243,549 | 1,323,817 | 1,305,025 | 1,249,977 |
| 256 | Separate RHS | 631,808 B | 1,220,963 | 1,525,613 | 1,449,473 | 1,227,391 |
| 256 | Separate RHS | 2 MiB | 1,220,963 | 1,301,231 | 1,282,439 | 1,227,391 |

At 32 B/tick, only the direct DMA stream preserves both reader
deadlines. It saves 18,528 ticks at 631,808 B and 17,751 ticks
at 2 MiB in both bank organizations. On unified banks at 2 MiB,
the raw skip is available at 1,162,377 versus 1,227,859 and
row-zero QKV at 2,180,707 versus 2,215,530. The two routes
that stage the original operands in SRAM fail both the final-time
comparison and the first-QKV condition in the tested schedules.
Splitting the RHS bank domain changes absolute time without
changing the winning route. At 256 B/tick, static storage wins
for both matched bank organizations and the stream finishes
6,428 ticks later.

This preserves a smaller advantage than the previous abstract-port
replay. A path from DMA into the existing vector logic and from
there to addressed LHS storage is the required capability in
this tested menu. Adding an independent RHS bank domain alone
does not make the staged route competitive. The result uses
declared bank service and the published finite arithmetic.
Absolute banked times should be compared inside the same bank
organization and dispatch model.

## Reproduction

```sh
python3 scripts/sana_qkv_feeder_banks.py --ports narrow --topology unified --output result.json
```

Repeat for both DMA profiles and `separate_rhs`.

The [results and access inventories](result.json.gz) come from
[hosted replay 50611705399](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50611705399)
at `snapshot/sana-qkv-feeder-banks-20261220`.
