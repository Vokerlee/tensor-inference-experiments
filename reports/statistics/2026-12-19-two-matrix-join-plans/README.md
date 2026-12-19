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

## Results and comparison scope

The corner-and-breakpoint test and the finite enumeration agree for all
format pairs in all six domains. The tested domains are independent
ranges of branch counts. No statistical correlation between branch
inputs is needed for either the difference or saturation result.

| Held graph | Worst error with two FP8 branches | Fastest static at one slot and common port | Independent absolute-error plan |
|---|---:|---:|---:|
| Positive join | 2.734375 | 7 ticks | 7 ticks |
| Difference | 2 | 5 ticks | 7 ticks |
| Saturating positive join | 1 | 5 ticks | 7 ticks |

With two result slots and a common port, the respective optima are
6, 4 and 4 ticks. Independent ports reduce the mixed-format cost by
one tick in the held positive join. Two narrow branches already saturate
the matrix issue rate in the other two cases. The results combine three
different choices. The receiver determines admissible format pairs.
The port configuration determines overlap. The accumulator reload
allows a one-slot placement at an explicit time cost.

The per-input oracle matches the joint static plan in each original
domain. In the boundary intervention, 627 of 1,221 count pairs allow two
FP8 branches. At one slot and a common port, the oracle saves 1,254
ticks in total before observing operands, averaging over these enumerated
pairs. These frequencies do not describe an input distribution for a real
model. An exact signal supplied too late may leave no recoverable
opportunity. This experiment prices the issue and join schedule, excluding
scale selection and temporary argument residency. Use it as calibration
of the graph-dependent choice. Measuring acquisition cost and testing a
strong semantic certificate on a non-scalar receiver remain separate.

## Reproduction

Run `python3 scripts/compare_two_matrix_join_plans.py` from the repository root.
[result.json](result.json) contains the maxima and schedules.
[Original hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50537648375)
and [boundary intervention](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50537719677)
executed the frozen protocol and its explicit follow-up.
