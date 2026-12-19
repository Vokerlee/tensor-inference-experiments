# Last-read placement at the SANA residual join

The [LTX comparison](../2026-12-19-last-read-static-controls/README.md)
reuses an inverse transform's working addresses. The
[GRN common arena](../2026-12-19-grn-common-arena/README.md) accounts for
active scratch and destination storage across a reciprocal dependency.
This transfer uses a different pattern. The skip enters normalization
before GLUMBConv and is read again for the final residual addition. The
captured [implementation](../2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py)
has no other read of that skip after the addition. Consequently the
normalization is too early to free it. The residual may take its address
after the addition's read. That decision is derivable before inference.
An extra consumer of the skip would change the lifetime.

Unlike the earlier [cut placement comparison](../2026-12-18-sana-residual-placement/README.md),
this check holds the carrier at exact BF16 and the join site fixed. The
gate is resident and the skip device owns one copy. The operands are the
captured projection, skip and gate. Each plan uses nearest-even BF16
rounding on the gate product and again on the addition. The alias and
separate replay both match the same result bitwise for all 896 sampled
rows and 1,032,192 output elements. Samples come from 56 invocations.
Pairing the captured rows into cohorts does not establish their physical
arrival times.

## Fixed resources and static controls

Each two-row cohort has 18 N128 skip panels of 256 bytes. All skips are
ready when the projection stream starts. One skip load enters the vector
operation per tick. The rounded residual may write no earlier than the
next tick. The drain control adds one downstream read per result panel
on the same bank ports, starting after its entire output row is written.
The drain has independent service with a cap of one panel per tick.
The modeled boundary ends at those reads and excludes downstream compute.
Without the drain it ends at the last result write.

The full search finds the earliest completion over read/write stalls
and drain interleavings. It preserves the given projection and join
order. It compares one or two banks with one access per bank per tick.
Static placements include one bank, alternating banks within each row,
or alternation across row boundaries. Separate output can independently
select its stripe and phase; alias follows the skip's bank. An exact
event search within these maps is stronger than fixing addresses and
a single convenient calendar. It leaves out arbitrary bank maps,
different GEMM orders and software plans that evict or regenerate skip
data. Static last-use reuse is the alias plan.

## Results

The table uses the smallest completion over both tested staging depths
and all fixed maps at each stated projection quota. The queue counts
ready projections before the same tick's read. A quota of 18 is the
entire cohort. A “—” means the fixed arrivals overflow the quota on
every tested schedule. Source backpressure would change that experiment.

| Banks | Projection interval | Projection quota | Completion boundary | Separate ticks | Alias ticks |
|---:|---:|---:|---|---:|---:|
| 1 | 1 | 2 | Last write | — | — |
| 1 | 1 | 18 | Last read | 54 | 54 |
| 1 | 2 | 2 | Last read | 54 | 54 |
| 2 | 1 | 2 | Last write | 19 | 19 |
| 2 | 1 | 2 | Last read | 32 | 32 |
| 2 | 1 | 18 | Last read | 32 | 32 |
| 2 | 2 | 2 | Last read | 45 | 45 |

At one-tick projection spacing with a two-word projection queue and
downstream reads, the 32-tick plan uses a two-word vector staging queue.
One staging word instead gives 33 ticks for either placement. Both
32-tick plans stripe the two rows continuously across the two banks.
Alias reserves 2,304 bytes per bank versus 4,608 for separate addresses.
Charging the two pending projections and two ready residual words adds
1,024 bytes to either placement. The modeled subtotal is therefore 5,632 B
versus 10,240 B. The gates, initial skip preparation, norm workspace and
port-control logic are outside these subtotals.

The independent output mapping is consequential. Restricting separate
output to the opposite bank for each individual panel made the initial
search report 37 ticks versus 32 with a deep projection queue. With the
same striping permitted for the two independent address ranges, both
reach 32. The result supports a statically compiled capacity saving,
with no demonstrated completion advantage over strong static placement.
If the skip and result are served by a single bank at the faster arrival
rate, address reuse does not make the finite queue feasible.

## Reproduction

[The initial restricted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50543385200)
and [the full hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50543492086)
use pinned sources. [result.json](result.json) records 368 cases, 308
feasible schedules, the coordinate maps, replay sequence and archive hashes.

```sh
python scripts/sana_residual_bank_last_read.py \
    --archive reports/statistics/2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202 \
    --output results/sana-residual-bank-last-read
```

These are cohort-level layout and latency results under declared ports
and arrivals. They do not measure accelerator cycles, end-to-end speed
or energy and do not establish that the saved reservation changes whole
layer tiling.
