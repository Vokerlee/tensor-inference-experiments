# Minimal speculative weight prefix before a hardware lowering decision

The [source observation study](../2026-12-16-conv-observation-service/README.md)
loads missing weights after selecting a lowering. This experiment
asks how much of that load must instead complete before the current
phase is known. It reuses the four archived symmetric INT4
phases and the existing 192 source-to-receiver schedule settings.
Implicit im2col satisfies the zero-MSE receiving contract in every
phase. Winograd satisfies it in phases one and three. The first
promoted probe resolves phases one and two. The other phases share
its zero outcome and wait for the second probe.

The direct weights are warm. The two Winograd placements use
the same separately reserved cold weight panel, comprising 128
transfers of 256 bytes. The external link is available to this
cohort from a declared release until the choice or cutoff.
Probe reads use the original banked input stage. After selection,
the remaining Winograd weight load can overlap preparation and
must finish before the first LHS send. The test reuses the
argument and result reservations from the source observation
study. It holds fallback to both of its original first-output
and final-output deadlines, with a cutoff at the last decision
time satisfying both. When Winograd is selected, the first-output
deadline allows zero, 64 or 128 slots of slack over direct and the
final output must either improve by at least one slot or match
the fastest warm Winograd time among modes whose warm first
output meets the first deadline. These are modeled
service and storage conditions for a single cohort.

## Scheduling rule

For each compatible phase, calculate the minimum number of
predecision transfers that leaves enough time to load the
remainder and reach both deadlines. Only numerically safe and
individually feasible phases are targeted. When a slot is
available, take the maximum of the required prefetch totals
minus the transfer slots still available later on each compatible
branch. Issue a token if the prefetched prefix would otherwise
fall below that count. The same transferred prefix is useful to
either eligible Winograd path. A proof follows from the required
cumulative count at every history and the fact that the bound
can rise by at most one per available slot. The controller needs
no future outcome and sends the smallest feasible prefix on
every history under the stated assumptions.

The independent checker reconstructs the prefix in two epochs,
before and after the first probe result. It also schedules the
original resource graph forward from each actual decision,
including the untransferred weight tokens. The eager control
starts loading as soon as the link is available whenever any
branch needs a speculative prefix. It stops loading at the
resolved decision or cutoff.

## Strict final-output improvement

Each row covers 6,912 phase decisions. The without-prefetch
column counts phases where the same target is feasible with the
entire cold load after observation. Prefetch counts sum the
predecision transfers over all phases, including rejected ones.

| First-output slack | Improvement without prefetch | Improvement with prefix | Latest prefix tokens | Eager prefix tokens |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 450 | 596 | 4,380 | 10,884 |
| 64 | 1,188 | 1,228 | 4,144 | 5,560 |
| 128 | 1,896 | 1,920 | 2,976 | 3,336 |

With zero first-output slack, 146 additional phases can improve
the last result by loading a prefix. Rejected branches receive
2,190 speculative tokens under the latest policy and 5,442 under
the eager policy. For the separate warm-deadline target at zero
slack, prefetch makes 80 phases feasible, versus zero when the
load waits for the choice.

In the 128-channel, K128, single-port channel-aligned case with a
zero-slot comparator and a preparation rate of 16 adds per slot,
the direct first and last times are 236 and 812. To finish by
236 and 811, the controller must transfer 53 tokens before the
first report at slot 65. It uses slots 12 through 64. One more
token is necessary when the zero result leaves the later
Winograd-capable phase possible. In phase one, external Winograd
then finishes at 236 and 588 with its remaining weight load.
In phase two the same 53 transfers have already occurred before
the rejection is visible. The direct deadlines still hold, and
that wasted prefix is necessary under a causal policy that also
supports phase one's target.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49822171341)
checks 10,368 settings with four phase histories each. The
[archive index](index.json) binds the source, schedules and replay.
The model has one reusable speculative panel and reserved link
availability. Competing traffic, multiple unrelated speculative
panels, measured DMA latency, energy and model-level accuracy
were not part of this verification.
