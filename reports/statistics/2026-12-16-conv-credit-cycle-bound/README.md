# Hardware throughput bounds for implicit im2col and Winograd

The comparison uses three hardware data paths for the same convolution
cohorts: implicit im2col with a banked window generator, Winograd with an
external inverse transform, and Winograd with a local inverse transform.
It preserves the previously selected numerical tile actions, service rates,
resource orders, and memory capacities. The periods below are measured
in model ticks per four tiles.

The same tile program represents matrix issues, vector transforms, data
transfers, and dependencies induced by live buffers. An edge of weight
`w` and delay `d` requires at least `w` ticks between events `d`
input patterns apart. A cycle then requires a period of at least
`sum(w) / sum(d)`. Within-pattern edges form a DAG. Replacing maximal
within-pattern paths with weighted edges between cross-pattern
dependencies gives the exact maximum cycle ratio of the graph.

The bound relaxes the mutual exclusion of the forward and return link
lanes while preserving their dependency graphs. The final lower bound
is the larger of that ratio and total shared-link work per pattern.
An independent audit checks the cycle attaining the relaxed ratio and
integer timing potentials satisfying every edge at that ratio. A
[previous repeating schedule](../2026-12-16-conv-lend-period-witness/README.md)
gives an attainable upper bound with the actual one-token lending rule.

## Results

| Calendar | Implicit im2col at bound | External inverse at bound | Local inverse at bound | External strictly faster than local |
| --- | ---: | ---: | ---: | ---: |
| `FR` | 44 / 64 | 24 / 64 | 44 / 64 | 20 / 64 |
| `FFFFR` | 42 / 64 | 24 / 64 | 45 / 64 | 21 / 64 |

Across both calendars the cycle bound improves on aggregate resource
work in 294 of 384 settings. The witnessed period meets the improved
bound in 223 settings. The largest upper-to-lower-bound ratio
is about 1.32. Both Winograd placements keep their certified throughput
advantage over implicit im2col for all 64 matched workloads per calendar
in this grid. The external inverse strictly beats the local inverse in
41 of 128 comparisons. The placement intervals overlap in 87.

For the signed-filter LTX-128 cohort with a 10,240 B result budget and
`FFFFR`, both Winograd placements have the same aggregate work floor
of 512 ticks. The external inverse has a lower bound and a repeating
schedule at 552 ticks. The corresponding values for the local inverse
are 568 ticks. Implicit im2col has a lower bound of 1,032 ticks and an
attainable period of 3,100 / 3 ticks. The bounds distinguish inverse
placements even when aggregate work alone gives identical estimates.

The [hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49781151609)
checks 371,544 original edges across 192 graphs and compares 128
placement pairs. The [archive index](index.json) records the source
snapshot and the evidence hashes. These results apply to the frozen
issue plans and modeled rates. Other mappings, memory organizations,
operator mixtures, and energy costs require their own evaluation.
