# GRN/FC2 admission by the actual output deadlines

The [aligned tail](../2026-12-20-grn-aligned-tail/README.md)
already prices each format and the shared result port.
This test asks whether the format conversion must finish
before the reciprocal is ready, or whether the compiler
can instead use both live output deadlines. The decision to
try the format precedes the numerical certificate, so an
admission must preserve a lawful BF16 fallback as well.

## Frozen comparison

Use 49,408 B of in-place storage on three archived blocks,
one projected attempt, the original 73-tick reciprocal window
and the 0- or 8-tick context-switch prices. An imposed burst on
the same port starts when FC1 releases the last input. Its
duration is known at launch. It represents the service of an
external client, with no allocation in this GRN arena. All
compared recipes see the same burst, and the raw plan defines
both first-output and final-output deadlines. Port, matrix,
certificate and physical reservations are charged as in the
parent. Neither an uncharged numerical test nor a belief about
the current row's eventual outcome is used by the guard.

A [pre-registered local prediction](protocol.md) subtracts the
two preparation ticks that can overlap the outstanding burst
before the projection reads its operand. For a busy time of
(b) ticks and context-switch cost (s), the measured accepted
decision time relative to source completion is
(54+s+\max(0,b-2)). A failed certificate skips the two-tick
record write and retains the original BF16 data. The serial
guard charges the full outstanding burst. The local guarded
calendars confirm the full finite recipe menu at the predicted
boundary, with the original no-burst runs as controls.

## Two deadlines give a different rule

| Context switch, ticks | Last busy tick count allowed by serial guard | Allowed by overlapped pre-reciprocal guard | Allowed by the two output deadlines |
| ---: | ---: | ---: | ---: |
| 0 | 19 | 21 | 23 |
| 8 | 11 | 13 | 23 |

In the endpoint follow-up, projection pays the switch that
the fallback would otherwise pay after the reciprocal.
Together with the skipped write, this adds (2+s) ticks to
the safe rejection window. At an occupied port duration of
23 ticks the sampled rejections preserve both raw deadlines.
Successful BF16+INT8 completes both outputs 14 ticks earlier
than raw in all three blocks and both switch profiles. At 24
ticks the successes could still save 13 ticks, but the
rejections from the narrower recipe miss both deadlines by one
tick. The rule therefore starts the raw plan immediately.

At 23 ticks the strongest tested **pre-reciprocal** recipe
menu also returns the raw schedule. Its final ticks are
4,235 or 4,243, versus 4,221 or 4,229 with the fixed
BF16+INT8 recipe gated by the output deadlines. The compact
attempt reserves 49,408 B even if the certificate fails,
against 49,152 B for raw. This is a conservative two-outcome
comparison. The observed rejected traces are INT8+INT8 and
price the preserved BF16 path. All three archived BF16+INT8
certificates pass. A policy with prior proof that a recipe
always passes can use a different success-only deadline.

The result supports a compiler guard on a fixed recipe
and a priced port reservation. It offers zero guaranteed
latency improvement on rejection, and the accepted saving
is local and small. It supplies no traffic distribution,
area estimate or whole-network evidence. A runtime selector
among multiple formats obtains no demonstrated advantage
over the fixed recipe here.

## Reproduction

[The local-window run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50635599096)
produced [local-window.json.gz](local-window.json.gz) at
`snapshot/grn-guarded-port-window-20261220`.
[The endpoint follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50635723525)
produced [endpoint-window.json.gz](endpoint-window.json.gz) at
`snapshot/grn-guarded-port-endpoints-20261220`.

```sh
python3 scripts/grn_guarded_port_window.py --output /tmp/grn-local-window.json
python3 scripts/grn_guarded_port_window.py --endpoints --output /tmp/grn-endpoint-window.json
```
