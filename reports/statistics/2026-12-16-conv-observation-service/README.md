# Causal phase observation before hardware convolution

The client is the [audited width-eight INT4 witness](../2026-12-16-conv-receiver-choice).
Every cyclic phase has the same source histogram. Direct im2col meets
zero receiving MSE in all four phases. Winograd meets it in phases
one and three. The receiving side input is known before source
acquisition. This test extends those exact numerical states with
192 archived [source-to-receiver schedule settings](../2026-12-16-conv-composed-service).
The schedule grid is a model of the hardware contract.

Two source words in the first patch distinguish the decision. We
compare availability at their archived late-read timestamps with
prioritized reads of the same words. Prioritization preserves every
source-prefix completion because it only changes order within the
first-tile priority. A second control stops comparing after the
first nonzero scalar. The other word remains a compulsory read for
the convolution. A comparator delay is charged after the required
data arrive. With a missing Winograd panel, the external link first
loads the specified bytes after the decision. This load can overlap
operand preparation, and the first LHS send waits for it.

For a fixed order, each candidate's finish is the maximum of its
base time, the observation release plus the critical tail from
its first preparation stage, and the post-observation weight-load
release plus the critical tail from its first LHS send. The fallback
uses warm im2col at the last decision time that preserves its baseline
final-output time. A timely observation can use the minimum-time
path from its safe menu. The policy compares cohort completion.
Protection of first-output latency would require a separate cutoff.
Both RHS views are reserved in the local argument-memory check.

## Results

The phase-one example at C64, K128 and a channel-aligned single
port has warm last-output times of 492 for direct im2col and 472
for local Winograd, in modeled slots. The two words arrive at 65
and 66 under either the late or priority schedule for this
particular configuration. Direct's latest completion-preserving
decision time is 80. The paired observer can therefore spend at
most 14 slots after the words arrive in this example. The phase-one
adaptive observer stops on the first word and has at most 15 slots.
With either probe and eight slots of processing, the selected
Winograd path retains the full 20-slot completion gain. With
16 processing slots the cutoff selects direct.

Loading one full 32 KiB Winograd panel after the choice, at one
256-byte token per slot, eliminates this witness's gain even with
zero comparator delay. The remaining schedules can hide some of
that transfer or have larger warm margins.

| Comparator slots | Missing Winograd link tokens | Late pair improvements | Prioritized pair improvements | Prioritized adaptive improvements |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 288 | 288 | 288 |
| 0 | 128 | 240 | 240 | 240 |
| 8 | 0 | 200 | 288 | 288 |
| 8 | 128 | 176 | 240 | 240 |
| 16 | 0 | 0 | 188 | 188 |
| 16 | 128 | 0 | 152 | 152 |
| 32 | 0 | 0 | 0 | 0 |

Each column has 768 phase/setting cases at a given delay and load.
In the tested schedules priority promotion needed no source reread
and did not increase peak retention after retiming at the direct
capture times. The independent audit checked both resident weight
views and conservative stage reservations within the separate
2 MiB argument and result limits. The four phases and service
settings form a synthetic grid. The result does not measure source
probe circuitry, decision dispatch, quantization latency, energy,
or real neural-network behavior.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49715101927)
replayed 92,160 decisions, checked the critical tails by forward
scheduling, independently verified source-port feasibility and
rejected three corrupted records. The per-setting source-read
witnesses, critical tails and choice counts are in the
[indexed archive](index.json).
