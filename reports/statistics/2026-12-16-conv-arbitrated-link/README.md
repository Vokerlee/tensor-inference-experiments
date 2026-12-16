# Convolution scheduling on an arbitrated matrix link

This replay uses the same archived implicit im2col and Winograd
masks as the [support-aware inverse comparison](../2026-12-16-conv-supported-release-service/README.md).
It keeps the first-site Winograd plane order and exact last-use
releases. The three pure paths are direct, Winograd with an external
inverse, and Winograd with a matrix-local inverse and activation
epilogue. The latter runs the same inverse DAG and sends only the
four completed spatial vectors. Its 16 plane vectors still travel
over a charged four-tick local path and occupy the same result byte
budget on that side of the interface. In every mode the final sink
is after the same vector arithmetic and requisite transfers.

A shared token carries 256 B; a padded LHS issue takes one token
and an FP32 result takes two. A periodic calendar gives each slot
to the feeder (F) or return direction (R). The two tokens of a
return can use separate eligible slots and idle capacity is not
borrowed. The separate-path control gives each direction a full
link and therefore has a higher combined bandwidth. A cyclic
staging credit holds each pending matrix vector until its actual
transfer. The result arena, converter and inverse/epilogue each
have their declared service and release dependencies. The emitted
schedule includes the calendar phase in its repeating state.

## Audited steady-period comparisons

Each calendar is tested under 128 matched cohort, byte-budget and
service settings.

| Calendar | Direct beats external Winograd | External Winograd beats direct | Tie | Local Winograd beats direct |
| --- | ---: | ---: | ---: | ---: |
| Separate directions | 0 | 128 | 0 | 128 |
| `FR` | 0 | 128 | 0 | 128 |
| `FFR` | 10 | 116 | 2 | 128 |
| `FRR` | 0 | 128 | 0 | 128 |
| `FFFFR` | 68 | 59 | 1 | 128 |

For a positive-filter LTX cohort with `FFR`, two ticks per transfer
token and a 10,240 B result budget, the period is 738 modeled ticks
for direct, 816 for external Winograd and 498 for local Winograd.
The external path has fewer matrix issues, but its egress work alone
requires at least 768 ticks. The local path has a resource-work
floor of 284 ticks. Its actual period of 498 includes the ordered
returns, releases and finite staging. Placement changes both the
use of the contested interface and the dependency timeline.

The `FFFFR` comparison makes local Winograd strictly faster than
external Winograd in all 128 settings. On the separate-direction
control the external inverse is earlier in 64 and ties in 64.
When each pure path can choose its own best calendar from the
four tested shared calendars, no setting has direct strictly
ahead of external Winograd. The two tested alternating schedules
never beat the fastest of the three pure paths in a matched setting.
The fixed-calendar reversals therefore depend on an actual link
allocation constraint as well as which inverse is placed locally.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49776547706)
checks 3,200 repeating paths over 640 settings. It independently
computes calendar indices and verifies the repeated state, input
and output credits, spatial completions and service bounds. The
[archive](index.json) contains the witnesses. These are service-model
results for the chosen warm source and weight fixtures. They do not
include measured device timing, energy, dynamic slot borrowing,
or weight reloads.
