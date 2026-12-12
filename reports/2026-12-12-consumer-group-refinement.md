# Consumer-aware group refinement: exact selection, limited additional opportunity

An exact selector for a restricted frozen consumer objective passed complete
finite enumeration. Selecting whole groups directly can improve on selecting
scalars and then expanding their mask. However, at width 128 a simple group-mass
rule matched the optimum on all eighteen standard constructed readouts. An
advantage remains only in an explicitly constructed narrow-boundary witness.
This does not justify a more expensive hardware selector or establish novelty.

## The specific question

[LAMP v1](https://arxiv.org/html/2601.21623v1) motivates selecting more accurate
intermediate components according to their consumer. Our gate changes the
legal actions to whole equal-cost groups. It studies the frozen matrix
`K = I - 1 p^T`, where `p` is a nonnegative vector summing to one. This remains
relevant to the ideal, zero-floor RMS-normalization componentwise objective.

Important version boundary: [LAMP v3](https://arxiv.org/html/2601.21623v3)
changes the softmax objective; our frozen v1 experiment must not be presented
as an improvement over that current softmax selector. Moreover,
[LampAttention](https://arxiv.org/html/2609.39361v1) already considers blocked
adaptive refinement and a dedicated accelerator. Adding blocks or hardware
to consumer-aware recomputation is not itself a new contribution. Its
multi-query online-softmax knapsack differs from this single-vector objective.

The probe concerns exactly that algebraic objective. It does not evaluate
softmax/RMS normalization in finite arithmetic, rerun a neural network,
certify a post-refinement Jacobian or claim end-to-end accuracy.

## Actions and controls

Every group contains at least two components. For the unrefined group set,
the objective depends on its total probability mass and its smallest component.
The selector enumerates which group contains that minimum; among the remaining
eligible groups, it packs the smallest masses first. This minimizes the number
of refined equal-cost groups for the frozen objective. Straightforward cost is
`O(G^2 log G)` for `G` groups, after current group sums and minima are available.
Unequal group costs are a different optimization problem.

Compare three complete selections against exhaustive group-mask enumeration:

- The anchor selector uses group mass and minimum-component information.
- The strong mass-greedy control refines largest-mass groups until the **same
  exact objective** passes; it is not deliberately weakened to an unrelated test.
- The scalar-greedy control refines largest individual components, then expands
  its mask to the required whole groups. That expansion is charged.

All-low and all-high masks and every intermediate mask are retained. The
frozen objective cannot accept a nonempty unrefined group at a threshold below
one; this is a property of that objective, not an impossibility of useful
adaptive precision under other contracts.

## Frozen domain and actual outcomes

Use every six-component vector over `{1,2,3}` with width-two groups, every
eight-component vector over `{1,3}` with width-two groups, and three declared
width-128 controls: uniform, clustered and narrow-boundary. Normalize positive
integer component weights algebraically by their sum. Standard thresholds are
`0, 1, 5/4, 3/2, 7/4, 2`. The boundary witness has one separately declared
analytic threshold. There is no model, seed, threshold or network-quality search.

| Width / threshold | Cases | Exact beats mass-greedy | Exact beats scalar closure |
|---|---:|---:|---:|
| 2 / 0 | 985 | 0 | 0 |
| 2 / 1 | 985 | 296 | 512 |
| 2 / 5/4 | 985 | 0 | 368 |
| 2 / 3/2 | 985 | 0 | 496 |
| 2 / 7/4 | 985 | 0 | 2 |
| 2 / 2 | 985 | 0 | 0 |
| 128 / all six standard thresholds | 18 readouts on three profiles | 0 | 0 |
| 128 / analytic boundary threshold | 1 | 1 | 1 |

For the boundary witness, the three groups have unnormalized components
`(383, 1, ..., 1)`, `(4, ..., 4)` and `(3, ..., 3)`, each of length 128.
Their total is 1406. At threshold `2297/1406`, refining the first group gives
objective `2296/1406`, while refining the largest-mass second group gives
`2298/1406`. The exact selector therefore uses one group where both controls
use two. This deliberately near-boundary construction demonstrates a genuine
algebraic difference; it provides no estimate of occurrence on neural inputs.

At width 128 the minimum-component correction is at most `1/64` of the
remaining probability mass. This explains why a mass-only control can be
strong and why a carefully chosen boundary can still distinguish them.
The small-width enumeration is a logic check, not an array utilization result.

## Verification and retained evidence

[Run 48933781511](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48933781511),
job 150502122509, succeeded on its first attempt at source
`4edba7cc39687c8b56f76dcd75fbc957a78639f6`.
Four tests and an independent auditor checked **988 complete constructed
cases, 9952 group masks and 5929 threshold readouts**. The auditor imports
neither producer nor core: it constructs literal integer entries of
`T I - 1 weights^T`, takes absolute row sums for every mask and independently
replays each scalar prefix. Here `T` is the sum of component weights.

The [complete evidence](statistics/2026-12-12-consumer-group-refinement/README.md)
retains all inputs, masks, objective values, selections, controls, audit and
the exact reconstructible log. The producer took 1.92 seconds / 55,672 KiB
maximum RSS; the auditor took 0.23 seconds / 25,496 KiB on the hosted CPU.
These are diagnostic runtimes, not chip timing or energy. No local numerical
execution, new parameters, source captures or receiving products were used.

## Decision and full costs

Park this exact-selector implementation as a practical optimization until a
specific useful regime beats the strong group control after acquisition and
selection costs. Keep its exact solution, boundary witness and negative controls
as supporting research. The group formulation is a narrow specialization;
its general optimization ingredients and blocked recomputation already have
prior art. No main research topic or novel hardware algorithm is selected.

For an illustrative equal-cost schedule, a low first pass of cost `C_L`,
observer/selection cost `C_O` and `r` high-group refinements of cost `C_H` each
beat an all-high computation of `G C_H` only if
`C_L + C_O < (G-r) C_H`. This charges the complete low pass. Feasible static
mixed or uniform-low controls may be stronger still. These symbols do not
supply physical prices or imply that accumulator precision changes throughput.

Actual panel scheduling also pays full-K recomputation, source retention,
RHS delivery, result state, consumer rerun and any mode transitions. The target
has 128 FP32 outputs regardless of operand precision; native BF16/FP8 input
geometry does not prove support for the proposed low-precision accumulation.
No arbitrary M128 batching or free sparse scalar execution is assumed.
