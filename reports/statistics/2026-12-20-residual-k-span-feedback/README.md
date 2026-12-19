# Does K-span scheduling pay for FP32 feedback?

The [whole-layer placement replay](../2026-12-20-residual-layer-placement/README.md)
found an on-demand skip and K-streamed schedule with lower backing traffic
for SANA. It left the cost of returning FP32 partials open. This comparison
keeps the saved SANA and ConvNeXt geometries, the 2 MiB argument and result
budgets, and the same full-row consumer. Each compared schedule maintains
ascending K per output and FP32 partial precision. Inputs and skip begin
in backing. No new tensor inference or hardware measurements are made.

## Static plans and service assumptions

A row cohort keeps a window of LHS K128 blocks and loops over output panels.
Within one K window it completes each near-core row subgroup before
switching context. Unpinned RHS blocks may be redelivered per subgroup, or
retained in argument memory for the full K window. In either case the
matrix engine must program the weights it uses. A one-K-block window
can keep the same programmed weights across its subgroups. Every
nonterminal window writes and then rereads the full cohort's FP32 state.
A full-K plan completes each subgroup before context change and has no
such feedback. A weight-stationary plan assembles whole rows via backing
and also completes the K reduction before releasing a subgroup.

The search covers each integer row-cohort size, K-window length, and
feasible whole-K RHS reservation in these families. It tests core capacities
of 32, 128, 342 and 512 N128 vectors. DMA reservations are single buffers,
double RHS alone, double RHS with one extra LHS K slice, and double both
full operand stages. These reserve storage. They do not prove that arrival
times hide a transfer. In particular 342 vectors mean 175,104 bytes of
near-core FP32 state, additional to the 2 MiB result-memory limit.
The hosted auditor enumerates feedback loads and stores and matrix
weight programming for the selected plans.

Backing, FP32 feedback, and RHS programming are separate byte counts.
The service comparison gives FP32 feedback unit cost, backing a weight
from 1 to 64 and RHS programming a weight of either 0 or 1. The sum
models serialized service. The maximum is a lower bound with ideal
overlap of those priced transfers. Both criteria are optimized separately
within each family. Arithmetic, bank-level stalls and DMA command startup
are outside these scores.

## Where the best tested order changes

With a 342-vector core, one DMA stage per streamed operand and equal unit
costs for FP32 feedback and RHS programming, SANA switches order as the
price of backing rises.

| Backing unit price | Selected static order | K blocks per window | Backing bytes | FP32 return/read bytes |
|---:|---|---:|---:|---:|
| 1 or 4 | Complete K | 23 | 28,737,536 | 0 |
| 8 | K windows | 12 | 27,230,208 | 9,437,184 |
| 16 or 32 | K windows | 6 | 25,722,880 | 28,311,552 |

These three layouts have the same 20,348,928 RHS programming bytes. With
double RHS buffering alone, full K still fits the 342-row cohort. The
6-block window with two pinned panels no longer fits that cohort, so the
selected window becomes 12 blocks at price 16 and 5 at price 32. Full
double buffering reduces the complete-K cohort to 171 rows in this menu.
Its lower performance is contingent on needing those two full buffers.

SANA also shows a favorable priced-transfer case with a 128-vector core,
double RHS and one extra LHS K slice. At backing price 8 and programming
price 1, the 384-row, 12-block schedule uses three core-sized subgroups.
Its serialized service score of 293,601,280 is below the best ideal-overlap
bound of 352,059,392 among the tested complete-K and panel-backing
families. The argument and result reservations are 2,064,384 and
1,770,496 bytes. This is a candidate for a timeline check under named
ports. The bound applies only to the transfer model and compared families.

The smaller ConvNeXt weights fit entirely in argument memory and the
backing count stays at 19,267,584 bytes. With 128 or more core vectors,
complete K wins the priced comparisons. With 32 vectors and unit price
for RHS programming, one-block windows reduce programming from
113,246,208 to 1,966,080 bytes while adding 94,371,840 feedback bytes.
They win serialized service but lose that ordering guarantee if the
transfers overlap. When RHS programming is free, the complete-K plan
wins at 32 vectors as well. This isolates a different reason to change
order while the byte count at the backing interface stays constant.

The result gives an architecture question with measurable inputs: the
slope of global-memory traffic versus result-bank feedback and array
programming at equal arithmetic. It neither prices physical energy
nor establishes latency for these networks.

## Reproduction

[The final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50544901096)
archives [result.json](result.json). It enumerates 569,036 plan instances
in SANA and 688,892 in the ConvNeXt geometry across the resource profiles.
The earlier runs restricted DMA buffering to symmetric modes and then
compared minimum serialized scores. The final run also minimizes the
ideal-overlap bound across all candidates in each family.

```sh
python scripts/residual_k_span_feedback.py \
    --parent reports/statistics/2026-12-20-residual-layer-placement/result.json \
    --output results/residual-k-span-feedback
```
