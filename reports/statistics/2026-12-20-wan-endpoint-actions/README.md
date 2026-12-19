# Admissible convolution plans at a temporal release boundary

This diagnostic asks whether equal early codes can hide a change in the best feasible convolution plan. It uses the 12 captured Wan regions from the [endpoint projection audit](../2026-12-20-wan-endpoint-projection/README.md). Each region holds its later frames fixed and constrains changes to the first frame to preserve its early endpoint scale and codes. Single-coordinate neighbors are adjacent BF16 values. Selected combinations are independently replayed through the full numerical paths. A second family combines disjoint within-tap changes of equal and opposite magnitude that also preserve the signed and absolute residual sums for each tap. Replay checks these sums and the early observation.

The receiving contract is either relative RMSNorm-output error at most $1/128$ or normalized temporal contrast error at most $1/16$, following the [earlier support test](../2026-12-18-overlap-rounding-support/README.md) for contrast. The metrics impose separate contracts here. The menu comprises wide direct computation (real-valued direct result rounded once to FP32 as a diagnostic), direct INT8, ordinary INT8 Winograd, and endpoint INT8 Winograd. The endpoint-only menu keeps direct INT8 and endpoint INT8. The issue costs are 216, 108, 72, and 81. The respective modeled calendar costs are 3510, 3510, 5656, and 4887 ticks. Direct INT8 inherits the wide-direct calendar comparator; it has no independent end-to-end timing in this audit. These modeled costs are held constant across variants.

Each row counts regions among the same 12. A gap requires an admissible plan common to the tested alternatives and a cheaper admissible plan for at least one alternative. An empty intersection is counted separately and can include a state with an empty menu.

| Numerical contract | First-frame availability | Different action sets | Issue gap | Calendar gap | No common action |
| --- | --- | ---: | ---: | ---: | ---: |
| RMSNorm | Raw frame retained | 2 | 2 | 0 | 0 |
| RMSNorm | Endpoint only | 2 | 2 | 0 | 2 |
| Temporal contrast | Raw frame retained | 3 | 2 | 0 | 0 |
| Temporal contrast | Endpoint only | 3 | 0 | 1 | 2 |

Of 18,413 admissible single changes, 2,497 change ordinary late-plane codes. Restricting the comparisons to the original and the balanced residual variants still yields different action sets and a positive issue gap in two raw-retained regions for each metric. The single endpoint-only calendar gap occurs at call 94, position 0, under the contrast contract. Its best common action costs 4887 ticks, and direct INT8 at a modeled 3510 ticks is admissible for some variants. Both contracts have two regions without a common endpoint-only action. Across all captured regions, wide direct is the only globally admissible static action in the full menu for either metric.

The tested summaries can therefore miss a change in admissibility or minimum issue count even with matched signed and absolute per-tap sums. Once raw backing is retained, no tested collision changes the minimum calendar cost under the declared comparator. Early release needs a separate fallback-feasibility test. These are finite captured-region and constructed-variant results. The fixed calendars support a conditional scheduling comparison and provide neither measured device timing nor a network-wide quality guarantee.

[Replay source](../../../scripts/wan_endpoint_action_sets.py), [structured result](result.json), and [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50550695785).
