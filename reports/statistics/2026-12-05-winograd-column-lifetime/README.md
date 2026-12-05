# Column-streamed Winograd lifetime evidence

- [Original column replay](winograd-column-lifetime-20261205/report.json.gz):
  all48 operators and120 hypothetical cohort storage rows.
- [Expanded storage alternatives](winograd-column-lifetime-v2-20261205/report.json.gz):
  identical4320 partial records and4521984 final FP32 values, plus360 storage rows.
- Both directories include execution logs and terminal commands.
- [Interpretation and reproduction](../../2026-12-05-winograd-column-lifetime.md).

Two compressed reports and four attachments retain all identities, accounting
components, actions and limits. Source tensors are regenerated from hash-bound
parents. Microbatch storage rows are analytical alternatives, not executed
feeder programs. Numerical replay verifies the fixed column inverse/order;
neither result establishes SRAM ports, latency, energy or full-network quality.
