# In-order packet staging for SANA feedback exceptions

The [exception-budget replay](../2026-12-20-sana-feedback-exception-budget/README.md)
found that distributed FP32 exceptions lose to exact static overflow,
while a prearranged contiguous mask can win at the same DMA byte count.
This replay tests whether a finite queue can recover the gain for a
distributed mask without changing the order of GEMM or its consumers.

The projection, K spans, tag lines, range-check cost, numerical formats,
1.5 MiB result arena and QKV receiver are inherited from that comparison.
Each prescribed mask is revealed in producer order after the range check.
The write queue appends wide records in the order they arrive and sends a
packed DMA transfer on reaching capacity or the end of the K span. Its
slot remains occupied through the DMA write. An ordered reload can begin
once the packet is saved and its read slot becomes free. A read slot is
occupied from the start of the fetch through the copy of the last record
to the matrix consumer. The replay checks these lifetimes and charges
all four staging transfers to the same result port. The packet address
is determined by the span and append index. The model assumes packed
DMA addressing and tag addressing within the existing tag-line budget.
It inherits the DMA byte rate and does not add a per-command latency.

The mask is still a controlled input. The test says nothing about the
frequency of wide records on new SANA inputs or the accuracy of a
range check as a predictor of the final error. The schedule uses the
same three list-scheduling policies as the parent and compares their
best feasible cases. The queue is causal with respect to the mask.
The reported scheduler is an offline replay of its task graph.

## Results

The table gives model ticks to final Q/K export with no early-tile
deadline. The exact static control takes 2,821,080 ticks.

| Wide records per cohort | Distributed DMA | Prearranged contiguous DMA | Distributed through queue | Local fallback | Queue SRAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2,918,328 | 2,676,569 | 2,671,165 | 2,662,294 | 48 KiB |
| 256 | 2,919,599 | 2,698,860 | 2,697,286 | 2,671,581 | 96 KiB |
| 512 | 2,922,432 | 2,750,109 | 2,770,075 | 2,682,814 | 96 KiB |

The DMA controls include the prior prefetch options. At a 900,000-tick
first-tile deadline, the queue beats exact for all three counts and
local fallback beats the queue for all three. No layout in the tagged
comparison meets the 650,000- or 800,000-tick deadline. A queue of eight
records is enough to beat exact at 64 exceptions, while both tested
eight-record layouts lose to exact at 256 and 512 exceptions. The
positive result therefore depends on storage provision as well as
ordering. For this memory budget the winning local fallback defers
any architectural case for a DMA queue. A further comparison needs a
capacity or port constraint that excludes the tested local fallback
while retaining room for the packet staging.

## Reproduction

Run `python3 scripts/sana_feedback_fifo.py --output /tmp/sana-feedback-fifo.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50579615123)
generated [result.json](result.json). The source is tagged
`snapshot/sana-feedback-fifo-20261220`. Its audit checks shared-resource
overlap and task dependencies, including packet slot reuse. Staging
traffic is checked against the exact inherited global overflow volume.
