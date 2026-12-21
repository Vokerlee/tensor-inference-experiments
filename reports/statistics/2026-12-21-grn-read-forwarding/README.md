# Forwarding exact GRN data from existing service

The [decision-copy replay](../2026-12-21-grn-decision-copy/README.md)
moved exact capture to certificate completion.
On acceptance the staging beat exceeded the local
arena. On rejection four serial copy ticks delayed
both FC2 outputs, while keeping the source resident
made the final output three ticks late. This check
uses the same 12 cases, taken from three saved
blocks, two modeled transition costs and two fixed
recipes. The late exact source consumer is still
constructed and has the same deadline. No network
evaluation or changed numerical certificate is used.

A no-copy primary schedule reproduces the archived
early-backed control's outputs, physical peak and
ordered transfers after dropping only the early
four-beat copy. It is not a valid complete schedule
until backing is supplied. Add exact backing writes
to idle slots without moving any original transfer.
An ordered 256 B beat holds FIFO space from being
available through completion of its backing write.
Serving each available beat in the first eligible
slot gives the earliest completions and the least
pointwise FIFO occupancy on this fixed calendar.

| Forwarding point and resource | Cases | Extra backing writes | Peak local arena | Peak FIFO | Change from early-copy FC2 outputs |
|---|---:|---:|---:|---:|---|
| Producer publishes both exact beats, same port | 12 | 2 | 49,408 B | 512 B | 0, 0 |
| Rejection: existing head read, same port | 4 | 2 | 49,664 B | 512 B | 0, 0 |
| Rejection: existing head read, separate write port | 4 | 2 | 49,408 B | 256 B | 0, 0 |

All successful writes finish before the same side
reader and still use 512 B of backing. The producer
fork can write at ticks 24 and 25. Its FIFO has
space in the existing local arena at that early
event. It requires the exact producer bytes to
be forwardable without a second source read.
At the raw head read on rejection, the shared
port cannot drain the first beat until the
second has arrived. The 512 B FIFO exceeds
the local budget by 256 B. A separate write
port removes this overlap under the stated
one-tick handoff. The results charge its write
service and do not infer it exists on the
target accelerator. A dedicated 512 B FIFO
would instead preserve the shared port calendar
at a different installed storage budget.

On acceptance we also model a distinct scratch
allocation. At certificate completion the 1,024 B
projected pair can retire if all its reads are
complete and the resulting aligned 512 B packet
remains in that extent without an extra move.
The 256 B capture latch can then use the retired
part. This variant fits 49,408 B on all eight
accepts and still spends four more ticks on
both outputs than the early control. That is
ten ticks earlier than matched raw. The layout
is conditional on a last-reader and placement
property the event model does not verify in
an implementation. It does not repair shared-port
rejection by itself.

With producer fan-out available, the early fork
is the stronger option on this calendar. It
keeps both FC2 deadlines and uses two fewer
shared-port beats than the original early copy.
This saves service, with no modeled output
speedup over that early copy. No claims are
made about broad application throughput or energy.

```sh
python3 -B scripts/check_grn_read_forwarding.py --output /tmp/grn-read-forwarding.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50823250983)
at `c79c32649fe9f6b35ce52d7630ded53bc520b816`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
