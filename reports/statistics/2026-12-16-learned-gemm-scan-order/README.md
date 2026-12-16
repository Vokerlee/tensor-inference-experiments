# Raw-port ordering changes the cost of early GEMM encoding

The [operand placement experiment](../2026-12-16-learned-gemm-operand-placement/README.md)
found slower periods for early encoding under strict row-ordered
access to the raw port. This run keeps that experiment's learned
ConvNeXt V2 panel, BF16 rows, diagnostic RMS receiver, certified
INT8 masks, two raw and two prepared slots, traffic, and all
service durations. The only modified dependencies serialize
scans and copies on the same raw port. There is also a separate
ingress stage, as in the placement experiment.

- **Serial** scans the current row, then performs its three copies
  into operand preparation before starting the next scan.
- **Paired** scans two rows in each pair before copying either row.
- **Rolling** scans one row ahead before copying the current row,
  bringing in the new row after the older raw entry is released.

The guard still waits for the full input row and early packing
still waits for the guard. Both interleaved orders obey the same
two raw credits, same preparation scratch and result capacities.
The early and late placements retain the same representation as
before. Within each placement, the auditor matches all operations
and semantic and capacity dependencies across the three orders
after removing the raw-port ordering edges. It verifies serial
read-port occupancy and per-boundary payload bytes. The periodic
bounds and repetition checks use interior windows before the
final drain of the lookahead.

## Early encoding closes most of the gap

Each comparison across orders or placements covers 36 settings
from three cohorts, two prepared-port rates, three observer
latencies and two link calendars.

| Comparison | Faster | Equal | Slower |
| --- | ---: | ---: | ---: |
| Early paired versus early serial | 30 | 6 | 0 |
| Early rolling versus early serial | 26 | 8 | 2 |
| Late paired versus late serial | 0 | 34 | 2 |
| Late rolling versus late serial | 0 | 32 | 4 |
| Early serial versus late serial | 0 | 6 | 30 |
| Best tested early order versus best tested late order | 0 | 28 | 8 |

For the high cohort with the 512-byte prepared port and the
FFFFR calendar, the periods below are exact in the declared
event model. The same row masks narrow eight of the twelve
K256 blocks per four-row cohort. Early still saves 2,048
prepared bytes in each direction per cohort.

| Observer ticks per row | Early serial | Early paired | Early rolling | Best late |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 80 | 68 | 80 | 64 |
| 24 | 144 | 120 | 96 | 96 |
| 96 | 432 | 408 | 384 | 384 |

At 24 and 96 ticks, rolling early reaches the compulsory observer
work of four observations per cohort. The serial order instead
requires the next scan to wait on copies dependent on the previous
guard. The scheduled scan can overlap the earlier guard with
the same read port, because that port would otherwise wait.

The preferred order also changes with the resource rates. At the
128-byte prepared port and an eight-tick observer, the high cohort
has early periods of 96 serial, 88 paired, and 100 rolling.
Moving the scan earlier can impose a new wait for a raw credit
before copies that could otherwise proceed. This is a fixed-order
comparison over three legal schedules. A controller that can
choose among eligible requests has a larger action space.

The [hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49820405764)
checks 108 event graphs, 216 periodic schedules and 50,760
dependency inequalities. The [archive index](index.json) binds the
prior evidence, implementation and replay. The results describe
causal scheduling at assumed software-model times and byte rates.
No new observer implementation, measured device time, energy,
or neural task accuracy enters the comparison.
