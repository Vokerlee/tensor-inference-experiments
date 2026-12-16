# Delayed numerator storage and late vector service

This replay takes the [verified LTX delayed SiLU payloads](../2026-12-16-ltx-silu-retention)
on 320 captured vectors and three imposed affine fixtures.
The original square sum supplies the same RMS denominator in
the reference and rounded paths. The early seven N128 panel
numerators use the archived prefix choices at absolute output
RMS tolerance 1/32 or 1/64. The final panel stays exact and
is outside delayed payload accounting. The decoder activations
are captured BF16. The RMS/affine/SiLU receiver and the affine
fixtures are declared models, with no downstream neural task
accuracy or physical timing interpretation.

Compose row-major producer service with an ordered vector
receiver. Before processing a row, reserve delayed payload
capacity. A row is freed when the vector replay finishes.
The BF16 reference reserves and holds 1,792 bytes. Static
compression holds that complete reservation, while refund
compression reserves 1,792 bytes and releases unused capacity
once its format sizes are known. Announced compression sees
the final compressed size at the start; it is a lookahead
oracle. Receiver waits for original RMS statistics. Producer
cost includes an optional encoding charge and vector cost
includes an optional decoding charge. These service prices
vary by fixture and describe model slots.

Since frees are FIFO, at each producer start the required
release prefix is found by subtracting the new reservation
from capacity and searching accumulated earlier live sizes.
The verifier independently reconstructs all timelines by
prefix index and enumerates exact/compressed policy sequences
for the eight-row oracle.

## Results

The 4,800 settings repeat 120 eight-row cohorts over two
tolerances, five capacities and four encoding/decoding
regimes.

| Comparison | Settings with strictly shorter modeled completion |
| --- | ---: |
| Refund compression versus static compression | 604 |
| Announced compression versus refund compression | 1,536 |
| Refund compression versus exact BF16 | 176 |
| Exact BF16 versus refund compression | 3,556 |
| Exact/refund mixing oracle versus either uniform policy | 176 |

A tight reservation can dominate the stored bytes. In one
eight-row identity fixture at 128 resolution and tolerance
1/32, compressed rows occupy 903 bytes apiece. At a 2,304-byte
capacity, announced compression completes at slot 207, while
refund compression retains the same numerical contents and
completes at slot 312. Exact BF16 finishes at 200 with the
declared service costs. At capacity 2,816, refund compression
finishes at 207 while holding the reservation until completion
still takes 312. The case separates stored length, guaranteed
reservation, and elapsed service.

The maximum mixing improvement is 11 slots over the better
uniform path. In that 256-resolution identity fixture, exact
BF16 finishes at 136 and refund compression at 137. Retaining
the first and eighth rows in BF16 and compressing the six
middle rows finishes at 125. It uses future case knowledge
to pick the policy sequence. Neither the oracle nor the
other schedules price a hardware format observer or a real
matrix receiver.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49735831795)
independently verified all reported scheduling comparisons.
The [first attempt](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49735640295)
halted in the verifier due to a malformed output newline.
The fixed snapshot retains the same producer. The
[archive index](index.json) pins inputs, source and the
successful original job log.
