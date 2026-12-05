# Current producer stripes and inverse/lifetime controls

- [Native replay](producer-stripe-receiver-20261205/report.json.gz):48 frozen
  operators,270 K/N stripe records,4320 unchanged integer/scaled leaves and
  three inverse orders per operator. Every old reference output is reproduced.
- [Independent check](producer-stripe-receiver-audit-20261205/report.json.gz):
  35389440 integer values,13565952 FP32 outputs,144 case statistics and all
  240 lifetime contracts;190 feasible witnesses and50 capacity rejections.
- All48 small NPZ files preserve per-region error/delta/cross-term statistics.
  The240 compressed lifetime records include disjoint buffer addresses,
  versions, explicit dependency reads/writes and action totals. The independent
  checker verifies127312 events without importing the schedule producer.
- Commands/logs and the development C1 exponent-spread counterexample log are
  retained. There were no failed native/audit jobs. Source3baeccd4 is public and
  clean;36 affected tests pass. RSS peaks834988/840236KiB are host resources.

Every attachment is hardlinked from completed immutable data, then
content-deduplicated. No large regenerated outputs, model weights or new neural
inputs are copied. Source inputs/parents and all code/scale/product/output
fingerprints remain hash-bound; current-script provenance is retained.

Source grids are quantized once and K stripes reuse those cells. In the actual
48-operator campaign, integer and FP32/exact-pack frontends match in all270 stripe
records. Synthetic low-channel/high-spread cases violate that equivalence or
exceed the floating exact codec domain; these limits remain explicit in code.
Inverse-before-channel-sum is established prior art and a comparison control.

Lifetime records are serialized semantic buffer events with logical transfers,
not bank-port, DMA-gather, pipeline timing or energy measurements. They use
hypothetical adjacent spatial cohorts, distinct from sampled patch adjacency.
Source/weight preparation, routing, codec throughput, general-memory fanout and
full-network quality remain separate obligations. Matrix events denote final
post-digit coordinates; they are not one physical matrix instruction.
