# Decoder reduction width, transform axes and output arithmetic

Four complete JSON payloads preserve two shape-only analyses and their
independent checks. The inputs are the pinned
[decoder profiles](../2026-11-30-decoder-geometry/README.md); no weights or
numerical activations were loaded. Source commits are public master commits
`eb23e592` and `a985adfe`.

The first screen compares direct, spatial F2/F4 and full 3D F2/F4. It chooses
the cheaper nominal direct or masked-transform work per boundary tile. The
second enumerates every F2 axis subset with fixed masked boundaries and counts
input transforms, inverse operations, weight values and three output schedules.
Their boundary and candidate scopes differ; compare matched operators only.

The audits check 808 first-screen mappings and 2,712 axis alternatives, including
1,078 common mappings against the older video ledger. Tests independently
execute inverse graphs and enumerate 1,152 boundary cases. These checks do not
validate quantized network fidelity, physical traffic, target clocks or energy.

```sh
.venv/bin/python scripts/archive_statistics.py --verify \
    --output reports/statistics/2026-12-04-winograd-reduction-axis-costs
.venv/bin/python scripts/analyze_winograd_reduction_geometry.py \
    --output results/reproduced-reduction-geometry
.venv/bin/python scripts/analyze_winograd_axis_costs.py \
    --output results/reproduced-axis-cost
```
