# Joint precision and feeder residence at a fixed conversion budget

Use the 64 archived INT8 direct convolution cases at ordinary ReLU
tolerance 1/64. Keep the captured activation slices, synthetic
weights, covering scales, 32-lane signed coefficient intervals,
site-major copy order and first-use acquisition from the
[separate residence comparison](../2026-12-16-conv-format-lifetimes).
Each case uses the smallest common persistent capacity of the
archived masks. The conversion budget is the number of conversions
needed by the exact shared-source optimum.

The numerical constraints allow independent copy decisions.
The feeder may keep a converted source across multiple requests
or regenerate it from a still-live wide record. A mask is
accepted only if it passes the receiver guarantee and has an
attainable residence schedule within both budgets. The objective
maximizes saved array issues. The optimizer branches on source
owners and prunes with the best independent window counts and
an upper bound on the number of useful copies that the remaining
conversion budget could support. At a full mask, the exact
interval-retention solution determines the minimum conversions.

## Result

| Policy | Matrix issues | Narrow conversions |
| --- | ---: | ---: |
| Shared-source optimum | 3,828 | 373 |
| Joint optimum at the shared conversion budget | 3,814 | 373 |
| Independent-window optimum, archived mask | 3,660 | 520 |

The joint search and independent audit close the optimum in all
64 cases. The joint policy improves on the shared policy in five
cases and saves 14 issues over the cohort with the same per-case
conversion limits and capacity. It reaches the independent
numerical optimum in 43 cases. The remaining gap to that optimum
sums to 154 issues.

In the largest improvement, the positive-filter SANA case
`["SANA/8", 0, 0, 0, 0, 256, 256]` allows 17 narrow copies
with shared decisions, 21 under joint selection and 25 under
independent numerical selection. The joint mask uses nine
conversions with 3,588 bytes of persistent capacity, the same
two limits as for the shared policy.

The independent checker constructs the feasible window masks
from the captured inputs again, checks each published residence
schedule, and considers the source supersets that could fit the
conversion budget. No such superset allows a combination of
numerically admissible local masks exceeding the reported upper
bounds. Thus in these tested settings the number of distinct
active source positions is already a tight upper certificate.
The residence checks still establish that the optimizing masks
fit and meet the true conversion budget, including repeated
conversions, at the selected capacity.

These are modeled issues and conversion calls with supplied
scales, persistent storage, and a fixed trace. Selection latency,
physical converter and bank ports, matrix result state, task
accuracy and energy are outside the comparison.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49728510071)
retained the results and original compressed log. See the
[archive index](index.json) for the frozen numerical and feeder
case inputs.
