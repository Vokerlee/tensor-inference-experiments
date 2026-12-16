# Receiver-aware choice of a hardware convolution lowering

The experiment joins the exact [low-bit tile arithmetic](../2026-12-16-lowbit-convolution-vector-contract)
with the [bank-to-receiver schedules](../2026-12-16-conv-composed-service).
A periodic scalar row gives four phases of the same four source values.
Repeat the row vertically and across a declared number of input channels.
Divide the original filter by that channel count for each input slice.
All 128 output channels are equal. Summing channels recovers the scalar
reference and both quantized variants in exact arithmetic. Overlapping
windows cover the complete valid output of the 6×6 or 8×8 source patch.

Packed implicit im2col rounds at the spatial source. Winograd F(2,3)
rounds after the activation transform. The signed INT4 or E2M1 format is
fixed within each choice. Both Winograd inverse placements have the same
decoded arithmetic. The shared vector receiver applies bias, ReLU and
a mask. Four side-input cases select all positions or one first-tile
column, with an all-active or fixed threshold bias. All candidates use
identical side inputs at each tested state. The MSE divides by the
number of selected outputs. Bias and filter parameters are declared
as part of the numeric construction.

## Evaluated choices

For a fixed geometry, filter, format and MSE budget, group the possible
phase and side-input states by the information available at selection.
A path is safe for a group exactly when it passes the budget at every
state in that group. Among the safe paths, choose the one minimizing
the archived last receiver output time. A timing-only control picks
the fastest scheduled path. A full-information control knows both
the phase and receiving side input.

| Information at selection | Admitted cases | Missed cases feasible with full information |
| --- | ---: | ---: |
| Neither phase nor receiver side input | 826,368 | 1,205,952 |
| Phase | 1,153,536 | 878,784 |
| Receiver side input | 1,827,840 | 204,480 |
| Phase and receiver side input | 2,032,320 | 0 |

The 2,654,208 rows in these counts are a Cartesian grid of repeated
numerical cases, service settings, budgets and unresolved states.
The timing-only choice violates the receiving tolerance in 767,552
rows. In 145,664 rows the full-information menu gives a different,
feasible path. Other violations have an empty full-information menu.
The experiment compares exactly the declared finite case family.
The counts give no frequency estimate for a neural network.

The underlying service comes from the same synthetic dense schedules for
both formats. Observation, waiting for the side input, quantizer costs,
real model weights, hardware energy and numerical accumulation effects
are outside this experiment. The reconstructed result is exact for
the declared arithmetic. A deployment needs a receiving-error bound
that covers its actual input domain.

## Two matched witnesses

For the dense INT4 filter with lambda = 1/16 and mu = 1/8, hold the
6×6 source at phase zero and impose MSE at most 1/256. With the
all-position threshold receiver, im2col has zero MSE and Winograd has
87025/4194304. With the first-column active receiver, im2col has
4687225/16777216 and Winograd has 5625/16777216. The same source
requires different paths in these two states of the receiver's side
input. No common choice among the three schedules meets this budget.

For an 8×8 periodic INT4 source, the four phases have the same exact
activation histogram. At lambda = mu = 0, with the all-position
threshold receiver and budget zero, im2col passes in every phase.
Winograd passes only in phases one and three. In the archived C64,
K128 single-port timing case the fastest safe path takes 492 slots
in phases zero and two (direct), and 472 slots in phases one and
three (local Winograd). A common decision without phase information
must take the 492-slot path. This leaves 20 model slots for any
additional observation or wait before the benefit disappears.
Across the tested four-phase families with equal histograms, there
was no pair of nonempty **disjoint** menus at a fixed receiver.
The phase witness concerns attainable time. The side-input witness
concerns feasibility.

The independent checker used a one-dimensional rational transform
oracle, rebuilt safe intersections and replayed the timing selection.
It verified 144 numeric classes with 16 states each and rejected three
corruptions. [Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49714176803).
The [indexed archive](index.json) contains the numeric evidence,
selection counts and independent witnesses.
