# Sharing transformed columns trades frontend work for result residency

Multiple output-channel panels can share a prepared Winograd column. Under
the same argument/result budgets this reduces repeated input transforms and
range observations, but holds more result state and can increase weight
programming. The control is standard N blocking; it strengthens the comparison
for representation/quantization proposals rather than establishing novelty.

## Loop and memory contract

Reuse the [joint raw-source F2 inventory](2026-12-06-joint-raw-schedules.md).
For a block of B N128 panels, retain four prepared source coordinates and
their scales. Process K groups, transform columns, coordinates, panels in the
block, then spatial rows. Every N panel retains its original K/column arithmetic
order; no source quantization or receiving product changes. Both cohort-outer
and panel-block-outer arrangements are counted, with retained source or K stripes.

The2MiB argument arena pays raw source, the four-coordinate code/scale cache,
scratch, padded weight slots and directories. The2MiB result arena reserves
`B × (3072 × R + 4096) + 512` bytes for R spatial F2 windows: a full six-plane
receiver and control allowance per active panel, plus one shared retirement
vector. This is a conservative capacity contract, not minimum controller area
or bank feasibility. The im2col buffer is outside arguments in this screen.

Source encoding and transforms repeat once per panel block instead of once
per panel. Matrix input/output packets, products, per-N inverse work and final
outputs remain unchanged. Prepared-code reads still repeat per N panel; code
writes and scale construction can be shared. The added access counters denote
valid logical values, not physical SRAM transactions or eliminated wire transfers.

The old coordinate-rematerializing stream has only one prepared row. It cannot
receive this sharing benefit without a column cache or extra context changes.
It remains an unmodified strong control in every comparison.

## Count tradeoffs on recorded shapes

The following witnesses first minimize programmed weight codes, then the listed
general source/weight bytes, then input-transform additions. B1 selects across
both old column and streaming controls; B2 selects the new retained-column
controls. These selectors are declared count objectives, not energy optima.
All other plans, including B4 where applicable, remain in the capsule.

| H×W, C→O | Programmed code MiB, B1 / B2 | Listed general MiB, B1 / B2 | Input additions, billion, B1 / B2 |
|---|---:|---:|---:|
|128×128,1024→512|56 /104|182.40 /159.54|0.8053 /0.2684|
|256×256,512→512|100 /200|323.03 /258.71|1.6106 /0.5369|
|512×512,512→256|200 /400|647.78 /517.50|3.2212 /1.0737|
|512×512,256→256|100 /200|186.73 /169.38|1.6106 /0.5369|

The threefold addition difference combines two established effects: the column
graph uses32 additions where rematerialization uses48, and B2 shares that graph
across two panels. Against a matched column graph, sharing alone gives a factor
of two. It must not be credited with the entire stream-to-column difference.

For the256px C512→512 witnesses, B1 uses a26×26-window cohort and25 cohorts;
B2 uses13×26 and50 cohorts. At B4, the selected13×13 cohort needs100 cohorts
and400MiB of programming, while additions fall to0.2684 billion and listed
general bytes rise to339.92MiB. Larger N reuse therefore does not monotonically
improve every resource. General-source/weight transfers and PE programming
describe different edges; their byte totals cannot be summed as energy.

## Verification and implication

All16 B1 column profiles reproduce their original count fields, capacities and
frontier entries. The independent audit rebuilds223 frontier rows in40 profiles,
source extents, aligned arenas, every listed work counter and133 chronological
MRU/MIN cache comparisons. A phase's context order is explicitly checked to be
a fixed permutation of distinct panel/K/plane identities. Twenty-three saved
same-rectangle comparisons retain paired work/transfer counts.

Fifty profile-local views are not dominated on the existing nine count axes by
any old retained/striped, column/stream, cohort/panel, padded-MRU control. They
are not fifty unique physical winners. Completeness over all schedules, tails,
bank ports, producer readiness, result/weight arbitration and physical energy
are not proved. This is a capacity/action study, not a new neural forward or
an independently executed numerical path.

[Full statistics and reproducible sources](statistics/2026-12-08-multi-panel-columns/README.md)
preserve every plan and resource record. Peak memory is107,663,360 bytes under
the3GiB/no-swap guard, with no high/max/OOM events. CPU duration is not target time.

Use this stronger raw-source control before attributing repeated-transform
savings to an encoded producer. A subsequent combined comparison must give
producer-coded and transformed-cache alternatives the same blocking option,
pay their extra digits/metadata and retain the actual source/receiver arithmetic
contracts. This screen alone does not choose a dynamic policy or an energy winner.

The [three-representation follow-up](2026-12-08-panel-representations.md) now
adds a paid single-coordinate cache, producer digit-cache/copy/direct-fill
controls and inherited materialized raw INT8. It keeps both the earlier
column-only comparison and the full signed action tradeoffs.
