# Borrowing idle slots on the convolution link

This replay freezes the [same admissible convolution masks](../2026-12-16-conv-timed-format-service/README.md)
and the supported separable inverse dependencies. It compiles each
12-tile stream into one ordered event program. The program fixes
source credits, conversion prerequisites, matrix issues, the
two per-direction token orders and each receiving vector task.
Result slots are assigned cyclically and held through their precise
reuse boundary. Both policies use the same event program, including
the same in-place arithmetic and memory assignments.

During a transfer slot the reserved direction goes first if its next
token is eligible. The lending policy gives the slot to an eligible
token of the other direction only if the owner has none. A loan
ends before the next slot boundary; the 512-byte FP32 packet can
therefore still split over two slots. In the fixed-order event model,
earlier transfers release successors earlier. Induction over the
reserved schedule gives event-wise domination because a ready
reserved token keeps its slot or has already completed. This guarantee
uses the token-sized loan and the fixed nonlink execution order.

The model uses separate transfers for local Winograd plane storage.
Only its four spatial output vectors cross the shared link. For
external Winograd, all 16 plane vectors cross. Direct im2col sends
four spatial vectors. The numeric masks, input tensor, warm weight
assumptions and result byte budgets are paired. This program fixes
the inverse and memory allocation order, so its fixed-calendar numbers
are a new matched control rather than a replay of every adaptive
choice of the [previous scheduler](../2026-12-16-conv-arbitrated-link/README.md).

## Audited results

The independent timing verifier checks 2,864,880 paired event deadlines
across 1,152 traces. It observes no later event under lending and
1,142 strictly earlier final outputs. It also checks every result and
raw input lease against the matched memory capacities.

| Calendar | Direct beats external Winograd with reservations only | Direct beats external Winograd with lending | External beats local Winograd with lending |
| --- | ---: | ---: | ---: |
| `FR` | 0/128 | 0/128 | 76/128 |
| `FFR` | 12/128 | 0/128 | 89/128 |
| `FFFFR` | 69/128 | 0/128 | 92/128 |

For a positive-filter LTX-128 cohort with `FFFFR`, one tick per
token and a 10,240 B result budget, the twelfth tile returns at
2,042 ticks for direct, 2,089 for external Winograd and 1,325 for
local Winograd with reservations only. Lending changes these times
to 2,019, 1,160 and 1,195. The external inverse borrows 291 return
slots, and the unused slots through its final return fall from
1,492 to 563. With four reserved feed slots per return slot, helping
the return direction changes both path rankings in this pair.

The invariant is about how a single token is scheduled. A loan of
a complete nonpreemptible FP32 packet can occupy a later reserved
slot. Changing the execution order of a vector server can also break
event-wise domination. The test measures completion inside a finite
12-tile stream. It does not certify its asymptotic period, dynamic
placement selection, real-device timing or energy.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49778756133)
uses actual completion events to reconstruct readiness independently.
The [archive](index.json) contains the timing and slot-accounting
records.
