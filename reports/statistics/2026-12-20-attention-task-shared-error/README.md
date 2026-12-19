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
