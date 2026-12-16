# Timing reserves and numerical credit for streamed RMSNorm

This experiment holds the reconstructed quality model, fixed
matmul menus, four captured SANA/LTX tiles per cohort, declared
im2col and Winograd paths, standalone synthetic-weight GEMM,
and two service profiles from the [streamed RMS receiver replay](../2026-12-16-streamed-rms-receiver).
The normalized RMS tolerance is 1/64 and an observed tile
pays eight modeled slots. Compare the RMS receiver with and
without its unchanged residual fixture. The approximation
recomputes its own RMS denominator.

A wide continuation is the fallback before paying a local
observation. Every selected action must preserve some wide
continuation within the chosen deadline. The greedy selector
uses the earliest projected end with that suffix, breaking
ties by the current squared error. The zero-slack policy
keeps tightening the deadline to the new wide completion.
The two- and eight-slot slack policies can retain some of
their former deadline if they have just made a faster
choice. The fixed policy always uses the initial wide deadline.
They do not consume future activation observations. Supplied
exact final normalization energy is a separate information
control. All policies must retain the wide baseline time
guarantee under the modeled service.

An offline joint frontier sees all future tile certificates
but must still pay for an observation where it uses its
information. It considers observing and skipping rather than
always observing when the timing guard permits. Every branch
uses the fixed wide deadline. A monotone physical-state
signature compares the resource clocks, conversion credit,
ordered input releases and output storage credit. The
numerical comparison either keeps the reference energy lower
bound and squared error upper bound or their exact remaining
credit. For reciprocal target k, that credit is
(4 k² − 1) times reference energy minus 4 k⁴ times error.
It has the same additive update for both candidate prefixes
under the same future actions. This suffices for the
particular fixed tangent certificate; it does not summarize
an arbitrary downstream objective or alignment bound.

## Results

The table gives the number of cases matching the offline
optimum, out of 32 for each receiver and information setting.
The residual receiver gives the same counts as the RMS-only
fixture. The 2-slot, 8-slot and fixed policies have the same
time in this grid.

| Producer and reference information | Tightening deadline | 2-slot slack | Fixed deadline |
| --- | ---: | ---: | ---: |
| Convolution, prefix energy | 30 | 30 | 30 |
| Convolution, supplied exact energy | 26 | 26 | 26 |
| GEMM, prefix energy | 25 | 32 | 32 |
| GEMM, supplied exact energy | 24 | 32 | 32 |

With prefix energy, two slots of slack improve 7 of 32 GEMM
settings without slowing any. With exact supplied energy,
they improve eight. The observed SANA/4 GEMM counterexample
changes from 53 slots with exact energy and strict tightening
to 50 with slack or a fixed deadline. The prefix-energy
control already gives 50. On positive LTX-128/9, the slack
rule reduces 53 to 48 with either information source.

In the convolution fixture, relaxing the deadline changes no
reported finish. In particular, exact energy gives 359 slots
versus 357 under the prefix-energy policy on one positive
SANA/16 case for every greedy deadline rule. The offline
exact-energy optimum is 357. The remaining gap therefore
cannot be attributed solely to the timing guard. This model
also constrains how tile choices consume numerical credit
and change later resource availability. The experiment has
not isolated a unique cause of the convolution gap.

Both joint frontier representations give the same offline
optimum in each setting. The credit representation expands
14,618 candidates versus 14,630 with separate energy and
error ordering. The small frontier count difference is
not the main storage consequence: for admission at the
fixed tolerance, one numerical integer can replace the
two ordered quantities. Physical clock and occupancy
state is still required. This simplification is not valid
for a changing tolerance or for all RMS certificates.

The independent checker replays feasible device-service states
and actual recomputed RMS error for 5,128 tile decisions.
Twelve offline controls across the two producer families
and information modes are also checked by exhaustive
depth-first search without the compiler's dominance rule.
The first two attempts had a result layout mismatch between
the producer report and independent checker. The [corrected
hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49763112982)
uses the nested policy record. The [archive index](index.json)
binds the full replay. No native normalization rounding,
actual controller or hardware time, task accuracy or energy
was measured.
