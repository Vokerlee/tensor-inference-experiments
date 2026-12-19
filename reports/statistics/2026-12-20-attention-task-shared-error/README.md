# Common descriptor geometry at a classifier vote

## Protocol

Reuse the [task receiver check](../2026-12-20-attention-task-receiver/README.md).
Keep the 100 discovery queries, four policies, full fixed gallery and
late oracle norm of the normalized descriptor displacement. Compare
independent score boxes with score intervals from a spherical cap and
forced pairwise ordering in that cap. All score perturbations come
from a single unit descriptor in the cap. A positive minimum inner
product with a difference of two gallery vectors fixes their order.

Choose the top 32 candidate neighbors as anchors, independent of the
actual displacement direction. A gallery item loses top-five
eligibility if at least five anchors are guaranteed ahead of it. An
anchor must be in the top five if guaranteed ahead of at least
all but four other items. Combine these constraints with the earlier
interval vote certificate. The finite rule still relaxes the joint
score geometry. A separate hypothetical oracle reveals one residual
projection along the current fifth-versus-sixth score direction,
which is chosen before observing the residual. Its cost and
availability before format selection are open. Check certified
outputs and forced memberships against the wide archive. Relative
score bounds and a stricter task decision can reveal whether it is
productive to carry direction through the graph.

## Results

The scalar box control reproduces the earlier 25/100 uniform
INT8 certificates and zero for each INT4 control. Every
anchor inclusion and exclusion agrees with the archived wide
ranking, and every certified vote agrees with the wide class.

| Policy | Scalar score box | Unit-norm cap | Cap and pair constraints | Plus one oracle direction |
|---|---:|---:|---:|---:|
| Uniform INT8 | 25 | 34 | 48 | 48 |
| Q4/K8/V8 | 0 | 0 | 1 | 1 |
| Q8/K4/V8 | 0 | 1 | 3 | 3 |
| Balanced rank4 QKV4 | 0 | 0 | 0 | 0 |

For INT8 the anchors exclude a median 1,992 of 2,000 gallery
items from the top five and force a median three. The two
single-role INT4 profiles exclude a median 1,605 and 1,793 but
force zero. The surviving uncertainty about class votes is much
larger. The coherent descriptor geometry eliminates a substantial
part of the interval relaxation loss for INT8. One boundary
direction measured against the actual wide descriptor produces
no additional certified votes for these policies and queries.
It does not rule out more useful fixed directions.

For any pair, the spherical cap uses (q^mathsf{T}u ge
1-r^2/2) for the candidate unit descriptor (q), unknown
reference unit descriptor (u) and a supplied Euclidean bound
(r). Split the gallery difference into components parallel and
orthogonal to (q) to evaluate its worst score difference over
that cap. Outward numerical padding and archive checks match the
earlier floating audit. The scalar projection oracle intersects
the resulting score boxes with the residual-radius bounds after
subtracting the measured component. Both keep the same reference
and class vote.

The class bound still relaxes the partial order and the full
joint geometry. The test prices no early propagation of (r).
A dense implementation of the anchor check uses up to 64,000
pair norms per query if they are not cached. They depend on the
gallery only, so a table is an alternative, at the cost of state
and memory bandwidth. Neither interface is a proposed accelerator
guard. This result identifies the conditions under which a
stronger receiver model matters, and gives a negative result for
the tested one-direction observer.

## Reproduction

Run `python3 scripts/compare_attention_task_shared_error.py` from the
repository root with pinned NumPy.
[result.json](result.json) contains the eligibility and mandatory
item counts, score-box decisions and per-policy totals.
[Hosted run 50542209310](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50542209310)
uses [source 09e0b290](https://github.com/Vokerlee/tensor-inference-experiments/tree/09e0b290f10087ef2fb2d9f9d084392dda015ef4).
