# Site omission, shared error credit, and commit groups

On 232 archived LTX Conv3d regions, this replay jointly chooses a
finite convolution route and which of the four spatial sites in a
tile to evaluate. The quality comparison uses the first N128 panel
and two archived INT8 convolution results against the same FP64
reference. Eight spatial tiles make up each region. Evaluate six
diagnostic receivers: individual values, horizontal/vertical
differences, and the same three receivers with ReLU applied first.
Differences connect sites within tiles; the region error adds
disjoint receiver blocks. Every comparison uses the same fixed
requested outputs and the same relative RMS tolerance.

## Finite error accounting

An omitted site produces the known vector zero. A pointwise
receiver then adds independent error costs per site. A contrast
uses one of four costs according to whether each endpoint is kept.
For example, dropping only one of two equal nonzero endpoints
changes their zero reference difference; dropping both preserves it.
The audit checks the receiver error tables against direct
materialization in 8,832 comparisons.

Each stored binary64 squared error and reference energy is
represented on one exact dyadic lattice per region. The audit
optimizes finite action choices with those integer weights. It checks
1,299 small frontier and boundary cases, including a budget violation
that would round down to equality in binary64 addition. Regional
Pareto pruning uses both array-command count and receiving error.
This regional cost measure excludes intertile weight refill and
mode-switch costs.

## Approximate omission rarely reduces work here

At RMS 1/64, permitting omissions leaves the number of eligible
regions identical to the best full-computation options in all six
receivers. For individual outputs and horizontal contrast, the
oracle also saves zero array commands relative to the minimum full
choice under each identical regional budget. After ReLU it saves
426 of 110,592 commands, about 0.39%. Only operator 44, the
48-active-lane tail, contributes command savings at this tolerance
across the six receivers. In the cold-prefetch timing model at
RMS 1/64, omission speeds up 14 of the 1,575 eligible ReLU tiles
and saves 1,052 of 483,890 modeled ticks before observation costs.
These are upper bounds for the compared omission menu using
reference error information. They concern the retained learned
samples and this panel geometry.

## Commit frequency changes the eligible route programs

Use the full-computation baseline with route selection on each tile.
Apply the same RMS 1/64 receiving budget cumulatively, wherever a group
commits. A four-tile commit checks the first four tiles and the final
region. Each case uses the fixed raster order and lets the oracle
find an admissible route program. The independent-tile column
allows omissions, but in this table the checked-prefix coverage
is identical with or without omissions.

| Receiver | Independent tile budgets | Check after each tile | Check after 2 tiles | Check after 4 tiles | Check at region end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Individual values | 209 | 215 | 216 | 217 | 218 |
| ReLU | 174 | 190 | 192 | 198 | 202 |
| Horizontal contrast | 51 | 102 | 140 | 148 | 152 |
| Vertical contrast | 41 | 103 | 110 | 149 | 151 |
| ReLU then horizontal contrast | 13 | 37 | 49 | 58 | 58 |
| ReLU then vertical contrast | 11 | 34 | 35 | 48 | 49 |

Thus the biggest observed difference concerns when a relative
quality budget must hold, even when every site is evaluated.
Checking every four tiles reaches 148 of 152 feasible horizontal
contrast regions, while independent budgets admit 51. A greedy
prefix policy using the current tile's measured errors can consume
credit that a later tile needs. It completes 31 of 37 prefix-feasible
ReLU-horizontal regions and 29 of 34 ReLU-vertical ones under the
same tolerance. These oracles use archived errors and reference
energies. A causal implementation needs error bounds available
before it commits and a physically feasible fallback strategy.

For C1024, keeping all raw BF16 input needed for one, two, four
or eight raster tiles requires respectively 96, 144, 216 and 288
KiB, allowing overlapping windows to share storage. One dense
FP32 output staging copy for the same groups needs 2, 4, 8 and
16 KiB, respectively, before metadata and copies. These are storage
coordinates for the declared group geometry. Conditional replay,
bandwidth and interaction with the live hardware budget need
separate physical evidence. The timing projections cover single
tiles and do not price a deferred region commit.

## Replay evidence

The [final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50007184076)
checks 1,392 region-receiver cases and preserves the exact-plan
choices, the compiled tables, and the modeled timing counters.
The [manifest](index.json) binds the five hosted logs, final
capsule and 64 frozen source and input blobs. Two early replays
caught a last-bit inconsistency between exponentiation and
multiplication in the all-zero audit. Three successful runs
agree on their overlapping result coordinates, with exact dyadic
budget accounting in the final pair.
