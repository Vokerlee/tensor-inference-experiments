# Static format and placement at a signed two-matrix join

The experiment applies the [format eligibility control](../2026-12-19-format-decision-deadline/README.md)
and [last-reader scheduling comparison](../2026-12-19-last-read-static-controls/README.md)
to a graph with two independent matrix operands and one vector join.

## Protocol fixed before execution

Each branch reduces K256 values selected independently from 1 and
129/128 with unit weights. The vector receiver is ReLU after a signed
sum and a fixed bias. Use a uniform absolute tolerance of two.
A compiler sees the graph, floor and ceiling on the number of elevated
lanes, and the resource contract. It enumerates four format pairs.
It bounds the error after the scalar join from the corners of the
two-dimensional operand-count domain and the ReLU breakpoints. A
simpler control sums the worst absolute projection errors. An exact
finite-domain checker evaluates all mixed counts in the smaller
calibration domain. The held domain uses independently wider and
offset count intervals.

The prediction is that a signed join and output saturation can both
make two narrow branches admissible where independent error budgets
cannot. In a positive join with both branches active, two narrow
branches should differ from one narrow branch at the same tolerance.
An allocator then selects the fastest legal static schedule with one
shared matrix unit and either independent or common load ports. Compare
two named result slots against one accumulator updated in place. The
latter uses one tick of accumulator reload on its second matrix issue
and the same FP32 rounding for this exact dyadic family. Charge the same
vector service to both paths. Record ideal per-input selection as an
oracle, giving it the same legal schedules and resources. No runtime
selector or device performance is claimed from a positive oracle gap.

The five original domains match the joint certificate exactly. They
all give the same format recommendation throughout each domain.
Run one boundary intervention separately after this first observation.
With the held positive join's shape and operand bounds unchanged,
raise its bias from 162 to 222 above the constant term. This moves the
wide pre-activation range from 282–350 to 222–290 in units of 1/128.
Its integer range straddles the tolerance of 256. Predict a nonzero
per-input oracle opportunity and no unconditional approval of two
FP8 branches. This engineered example is a sensitivity check beyond
the original held domains.
