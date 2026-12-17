# Partial learned LTX receivers with cold or resident RHS weights

The replay uses 232 frozen 2×4×4 spatiotemporal regions from 45
LTX decoder Conv3d calls. Split each region into eight spatial
2×2 tiles at single time coordinates. Compare direct implicit
im2col and spatial Winograd on the first N128 panel. One operator
has 48 active output channels and keeps the physical N128
reservation. Read the archived FP64 reference and the paired
archived finite outputs under their original operand quantization
and bias. These outputs are frozen; the replay performs no new
matmul and loads no model. Under the archive packet convention,
dropping a requested site does not repack the remaining
activation groups.

## Contract and physical mapping

The receiver requests either individual output sites, with or
without ReLU, or one or both disjoint horizontal/vertical
differences, with or without a preceding ReLU. Each nonlinear
contract evaluates the reference and the finite outputs separately.
There are 42 contracts per tile. The comparison uses the sum of
squared differences at the receiver and the same reference
energy for both routes. If reference energy is zero, eligibility
requires exact zero squared discrepancy. This measures a
numerical oracle for a common graph cut; ReLU and differences are
diagnostic receivers.

At channel width C, one direct site uses ceil(27 C / 256)
array commands. A Winograd plane uses ceil(3 C / 256).
Both pack all three temporal taps. These counts match all
90 archived full-tile route totals, including panel and region
multipliers. Distinct direct RHS blocks can be reused across
sites. Each transformed plane has its own RHS blocks. For
example, at C256 and four sites, array work is 108 versus 48
commands, while cold weight demand is 27 versus 48 distinct
blocks. Each block contains 32,768 INT8 codes and 512 scale bytes.

The timing projection uses a tile-local 512-row ring with the
declared split/shared bank controls, two dedicated separable input
and inverse stages for Winograd, and a common receiver calendar.
The source is written in temporal, spatial and channel order.
Project K256, 2 MiB operand and 2 MiB result storage, transform
rates of 512 or 2,048 additions per stage per tick, and a backing
fill rate of 4,096 bytes per tick. Reserve raw staging,
intermediates, bridge capacity and cast packets in the operand
budget before counting RHS slots. A warm view is feasible in
this model only if its used blocks fit. An ideal preloaded
projection is included as a bound without that gate.
The cold demand policies use the same LRU address stream.
One starts each miss after the previous issue and the other
starts the ordered fill once its cache slot is safe to overwrite.
This gives a feasible static lookahead comparator for the same
route and operand order. It retains the same compulsory and
capacity miss counts. The model omits steady-state cross-tile
overlap and physical validation of the private address mapping.

## Learned receiver feasibility

The counts below combine all requested masks of the stated size.
For all four sites, the two-edge contrast is the joint receiver
over both differences. Numerical evidence uses the original
paired finite tensors and their archived encoding.

| Receiver, requested sites, tolerance (1/64) | Both | Only im2col | Only Winograd | Neither |
| --- | ---: | ---: | ---: | ---: |
| Individual, 4 sites | 1,512 | 237 | 0 | 107 |
| ReLU, 4 sites | 985 | 590 | 0 | 281 |
| Horizontal contrast, 2 sites | 1,275 | 319 | 525 | 1,593 |
| Horizontal contrast, 4 sites | 642 | 148 | 266 | 800 |
| Vertical contrast, 4 sites | 580 | 137 | 275 | 864 |
| ReLU then horizontal contrast, 4 sites | 262 | 133 | 35 | 1,426 |

Keep operator, tile position within the region, receiver
and subset fixed. In any cohort, if the only-direct and
only-Winograd counts are a and b, the per-sample oracle
serves min(a,b) more cases than the best fixed route
in that cohort. Horizontal contrast at RMS 1/64 gains
122 cases over the best fixed choices across 1,080
operator/position/subset cohorts, with positive gains in
113 cohorts. The pointwise receiver gains five cases at
the same tolerance. This tests where sample-level adaptation
offers coverage beyond assigning a route once per operator
and spatial contract. It does not evaluate a causal selection
policy.

## Early ReLU removal as a measured upper bound

With perfect knowledge of the reference sign, all active lanes
are nonpositive at 54 of 7,424 spatial sites, including eight
entirely inactive tiles. Every such site belongs to
`conv_out.conv`, the 48-active-lane tail operator. All 44
full-N128 operators retain all their sites under this rule.
At a headroom of 5% of the tile's maximum absolute reference
value, 49 sites are removable. At zero headroom the
whole-site bound removes 756 of 229,952 direct commands and
344 of 107,264 Winograd commands, about 0.33% and 0.32%.
At group width 16 the sign oracle removes 407 of 58,112
group slots. Fixed N128 hardware cannot credit those group
slots as whole matrix commands if another lane group
still requires the site. This is a necessary-condition screen
for exact early elimination under the diagnostic ReLU;
eligibility is measured with oracle signs and before any
cost of observation.

## Cross-check with modeled arrival, cache and receiver service

In the declared isolated-tile timing model, direct completes
first in all 1,008 combinations of channel geometry, receiver
mask, port calendar and transform rate for each of the freely
preloaded, cold demand-fill and cold-prefetch profiles. Of these
combinations, both warm-fit views were infeasible in 252 at
C1024, owing to capacity. Direct completes earlier or is the
only resident candidate in the other 756. Results are timing
projections for this 3D geometry and these prepared schedules.

For the full tile at C256, 512 adds per stage and alternate
256-bank calendar, early prefetch changes the direct/Winograd
finishes from 362/691 to 259/439 modeled ticks. The cache
fill volumes remain 898,560 B and 1,597,440 B. In particular,
the smaller number of Winograd commands does not establish a
smaller cold RHS traffic demand. At the same C, these two
views both fit individually when resident, yielding completions
at 259 and 286. The modeled prefetch and warm views have
different physical residency requirements.

An outlier in the resulting joint choice is operator 11
(`up_blocks.0.upsamplers.0.conv.conv`), region 0, tile
(0, 1, 1), upper horizontal pair. Cold prefetch gives direct
978 ticks and Winograd 1,655. The receiver RMS discrepancies
are 1.606% and 1.535%, respectively. At the 1/64 tolerance,
only Winograd is eligible. This witness changes the admissible
choice even with an architecture model where the unconstrained
winner is consistently direct.

## Evidence

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50005265654)
covers 1,856 tiles, 77,952 common receiver requests and 90
original command totals. The [manifest](index.json) binds
the three successful snapshots, a failed prefetch-witness
control, all four logs, and 63 source and data identities.
The failed control imposed an anchored last input that made
both schedules finish at the same time. The corrected test
uses a witness that exposes the intended overlap while preserving
equal refill counts. The overlapping physical and numerical
outputs of the successful runs agree.
