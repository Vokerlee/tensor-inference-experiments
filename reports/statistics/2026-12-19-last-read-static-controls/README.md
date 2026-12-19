# Last read and the best static schedule

## Predictions fixed before execution

[The fixed-calendar replay](../2026-12-19-inverse-pair-reuse/README.md)
removes a named working-to-reader copy. Test a smaller separate pool on that
same calendar before crediting in-place storage with a timing advantage.
Track every interval from handoff write through the end of vector service.
The peak number of overlapping intervals determines the queue depth for
an unchanged FIFO calendar under unrestricted access.

Separately, test [early release with a shared service](../2026-12-18-receiver-credit-ownership/README.md)
with free static scheduling on a small constructed DAG. The normalization
reads its two inputs in its first tick and holds the vector unit for five.
A two-tick update into one of its input addresses enables a five-tick GEMM.
A one-tick join consumes the outputs of normalization and GEMM.
The prediction is that early release changes the best possible finish on
independent units, and leaves it unchanged on a shared unit. A branch
which reads the original address at tick three should postpone reuse.
Compare with the same branch reading a charged snapshot and with an extra
slot for the update. These are structural counterfactuals without model
weights or calibrated bank latencies.

## Results

The fixed LTX calendar reaches seven live handoff pairs. A separate shared
queue needs 35 KiB including all working slots, compared with 36 KiB for
named handoffs and 28 KiB for aliasing. All three use the original 29,356-tick
calendar under its port assumptions. The independent queue requires 3 KiB
more than the 32 KiB sensitivity budget. This lower bound freezes the
calendar and measures through service completion. A changed schedule or
earlier physical reads can change the required queue depth.

| Small graph | Reuse after first read | Reuse after normalization ends | Extra update slot |
|---|---:|---:|---:|
| Independent units, no branch | 9 | 13 | 8 |
| Shared unit, no branch | 13 | 13 | 8 |
| Independent units, branch reads original address | 12 | 13 | 8 |

The shared-case eight-tick plan uses the extra slot to run the update before
normalization. A shared unit therefore removes the advantage of early
release at fixed storage here. It still benefits from extra capacity.
With an independent snapshot port, the branch can read its one-vector
copy and the aliased update finishes in the original nine-tick schedule.
The extra update slot and the snapshot each reserve one additional vector.
Allowing the snapshot port is an explicit architectural assumption.

The checker enumerates priority orders of all jobs. For each valid order
it schedules each start as early as allowed by prior jobs on the same
resource and precedence constraints, including read offsets. Its choices
include idling a unit for a not-yet-ready high-priority job. This covers
all feasible static resource orderings in the constructed model. The nine
and twelve-tick cases therefore arise from a physical dependency in that
model rather than a priority choice. The original operands are supplied at
tick zero with no regeneration source in this graph. The controls preserve
dependencies and values and use no quantization.

Run `python3 scripts/compare_last_read_static.py` from the repository root.
[result.json](result.json) contains the optima and example start times.
[Hosted run 50535103841](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50535103841)
used [source 3640f125](https://github.com/Vokerlee/tensor-inference-experiments/tree/3640f125a4abfcd90285e2018d69006840f86be3).
