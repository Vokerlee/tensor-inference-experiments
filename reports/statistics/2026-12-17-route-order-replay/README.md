# Joint execution-route and issue-order search

This replay extends [connected route partitions](../2026-12-17-route-partition-replay).
It jointly chooses issue order and the matrix implementation used
by each declared decision group. Different orders share the same
source-arrival timestamps. The numerical conditions are imposed
at common vector receivers with exact archived candidate errors
and hard relative RMS budgets. Internal comparisons therefore
describe a bounded offline scheduling oracle.

## Physical state and independent validation

Each issue consumes a known set of source records. With shared raw
staging, a record remains live until its last user launches. For
an issued set \(S\), consider the arrived records whose user sets
are not contained in \(S\). Their total size first exceeds input
capacity at a time that is an exact deadline for the next launch,
under fixed arrivals and half-open lifetimes. Two prefixes with
the same number of issued tiles can free different records when
raw windows overlap.

Each issued tile reserves result bytes until the ordered return
stage completes it. The state retains a time-dependent live-byte
curve. The next tile may launch as soon as its desired result
reservation fits, its input is ready, and the matrix and setup
stages permit it. Two prefixes with the same issued set, live
labels, last route and RHS residency are comparable if one has
no later matrix completion, no larger future live result volume,
and no larger error or charged resources. The earlier label can
then follow any legal continuation of the later one. This
comparison allows different result footprints for im2col and
Winograd. A scalar count of outstanding records would lose that
distinction.

The search either retains live labels and numeric Pareto states,
or compiles a separate physical catalog for each complete route
assignment before attaching numerical costs. Physical dominance
within an assignment remains valid as the receiver data changes.
Pruning across assignments by physical cost alone could discard
a more accurate option. The archive checks both procedures against
complete issue orders and route assignments in 89 independent
small controls. The final control grid includes unequal result
sizes, RHS byte limits, shared input footprints, and independent
resource weights. An event oracle independently verifies every
saved frontier trace. In a three-node control, a fixed order
cannot accept two simultaneous arrivals with one slot. Serving
the ready ungrouped node first gives a valid completion in four
model ticks with the same arrivals and capacity.

## Finite learned schedule replay

The archive contributes 232 regions from 45 learned LTX
convolutions and six cohorts of ConvNeXt V2 projection rows.
The LTX routes are implicit im2col and spatial Winograd \(F(2,3)\);
the same captured output reference and output coordinates are
used in both. The receivers export local results and neighboring
spatial or temporal differences, with an additional pointwise
ReLU in one control. The GEMM variants use the archived block-
and lane-exponent outputs. These paired receivers are diagnostic.
[LTX output archive](../2026-12-02-ltx-encoded-convolution-controls) · [GEMM output reconstruction](../2026-12-17-learned-gemm-causal-scales)

The compared issue-order menus are fixed raster, fixed
interleaved, and any legal interleaving preserving the order
inside each of two streams. In the equal-credit pacing control,
the independent-tile LTX search finishes sooner than both
feasible fixed orders in 33 matched quality/profile comparisons.
It finds a feasible joint schedule in 37 comparisons where
both fixed orders are infeasible. For call 12, region 0, under
the identity-plus-differences receiver and norm tolerance
\(1/256\), its completion is 4,560 model ticks versus 5,040 for
the better tested fixed order. The pacing control uses
declared equally spaced arrivals and synthetic service prices.

## Banked releases and the storage boundary

A separate hardware model generates a fixed raw-arrival
trace from a 4×6×6 source region. Each bank reads one word per
slot with release and overwrite checks; the split-port replay
reads an older ready word first. The exact raw support shared
by both convolution lowerings is independently checked. The
release of one tile is the latest availability of a raw word
it needs. This readiness is common to both implementation
choices and all issue orders. Original bank depth, word
width, layout and staged source representation remain declared
model assumptions. [Earlier bank study](../2026-12-17-ltx-banked-lowering-schedule)

Two interpretations of that same arrival trace give different
capacity conclusions. Materializing a newly ready private raw
snapshot per tile at its release overfills a four-record queue
in every full-output banked case. Keeping source words shared
through their last launching user yields feasible candidates.
For the three grouping layouts, two diagnostic continuations
and five hard budgets, shared staging admits 2,844 of 6,960
full-output comparisons with a 256 KiB raw budget, and 3,081
with 512 KiB. These counts apply at either tested result budget.
None of the feasible full-output banked cases prefers a mixed
route or a flexible order over the best fixed-order option.
This failure concerns the modeled memory/weight organization.
It does not imply that changing feeder service or the retained
representation cannot improve the computation.

For the banked profiles, a direct result reserves 2,048 bytes
per N128 panel and the Winograd plane and inverse destinations
reserve 10,240 bytes per panel. The RHS model separately charges
each cold whole-layout bank using the frozen block counts,
33,280 bytes per block and a declared 4,096-byte refill
rate. The model reserves one tile's LHS packet storage from
the 2 MiB operand budget. When a complete RHS layout cannot
fit, the model streams its bytes and assumes no persistent
whole-layout reuse. It does not derive fragment-level reuse.
Matrix issues remain K256/N128; local inverse and vector-return
service use declared serialized costs.

## Physical output panels and weight residency

For the first region of each LTX call, a second replay keeps
only the first physical N128 output panel. This gives 44 full
panels and one panel with 48 active output channels. The final
case retains the hardware issue budget of a complete panel
while scoring only active channels. Raw spatial support is
the same as for the original tile; output and RHS counts are
reduced to the selected panel.

For the single-tile decision layout with a 512 KiB shared raw
budget and the 2 MiB result budget, all 228 feasible
panel-level cases choose a uniform route with cold modeled
weight refill. A control that makes the refill delay zero
preserves the declared byte counts and produces 38 mixed
decisions among the same 228 feasible cases. Fourteen
complete sooner under joint order selection than under the
two fixed orders. This is a timing sensitivity, not a way to
transfer those bytes without time or energy. A separate
control starts both entire weight layouts resident only in
the 12 calls where they fit in the same RHS allocation.
Of 48 feasible panel-level cases under that control, eight
select mixed routes and four finish strictly sooner under
joint order selection. For example, call 35 at relative
RMS tolerance \(1/64\) reaches 416 model ticks versus 418
for the better fixed order, using the same fixed raw trace.

The resource ledger separates K256/N128 issues, RHS refill
bytes, inverse vector additions and route-change count. The
fixed raw-trace repricing control attaches four different
nonnegative coefficient vectors to these counts, taking a
256-byte unit for the RHS coordinate. It filters by the
best feasible uniform-route deadline and the declared
numerical budget. Across 460 checked full-output and
panel-level comparisons, retaining the separate resource
dimensions finds no lower-priced solution than repricing
the scalar-effort frontier in this particular menu. These
tests exercise the exact resource accounting. The profile
controls are not measurements of power or of the relative
prices of physical links.

## Paced GEMM control and reproduction

The first pacing profile makes all 360 GEMM schedule/budget
combinations infeasible with the declared source capacity.
A producer paced every five ticks makes 34 of 120 comparisons
feasible for singletons and 34 for spatial pairs. The
temporally paired layout admits 17. In the spatial-pair
layout, flexible interleaving completes earlier than the
two fixed orders in 16 of the 34 feasible cases. This uses
the same matrix durations and candidate outputs throughout
the paired profile, with a vector-stage cost of one or three
ticks for the two layouts. It is an isolated source-rate and
receiver-service control.

The final hosted replay finished in 52.64 seconds with
253,072 kB peak resident memory. Eight successful snapshots
agree on the overlapping numerical frontiers and chosen
score triples. The two intermediate failures were due to an
assertion that every first output panel exposed 128 reference
channels. The corrected replay scores the active channels
of the final partial panel and retains its full physical
issue width. The archive index binds 106 input and source
files, the final result capsule, and all hosted logs.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49999017431) · [Evidence index](index.json)
