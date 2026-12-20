# Carrying SANA's QKV placement through linear attention

The [post-fence placement](../2026-12-20-sana-post-fence-placement/README.md)
saves time up to QKV export by retaining selected exact input tiles.
This replay continues from those output stores through the score and
query contractions and the vector quotient. Its receiver shape is
the [pinned SANA geometry](../2026-12-20-sana-native-receiver/README.md),
with 1,024 query rows and 36 heads of width 32. The 64-row output
tile is complete only after all twelve three-head groups publish.
Completion of the first three-head group is recorded separately.

Each Q or K tile needs all its corresponding projection panels before
RMS normalization and ReLU. The vector and DMA charges implement the
same published Q/K work on 128-row tiles with a row streaming window.
Each head's sequence score adds the token tiles in ascending order,
with one matrix issue for each of the 32 left rows per K128 block.
The model prices loading K and V from backing, converting and packing
the BF16 operands with the padded V denominator coordinate, programming
the K128/N128 block, and returning and reloading FP32 partial scores.
Only that head's 33 useful columns enter the next matrix product.
The quotient uses [complete BF16 head triples](../2026-12-20-sana-linear-heads/README.md).
It pays score and query packing, physical matrix issue and return,
division and the final BF16 backing stores. The declared casts and
arithmetic order are identical across schedules. This hardware mapping
is a service model, without a new comparison with native-model outputs.

The experiment reproduces the completion digests of the previous
QKV plans before adding downstream jobs. The former aggregate Q/K
suffix is replaced by the corresponding explicit jobs, so it is
not charged twice. The original matrix, result, argument, vector and
DMA service are shared with the new jobs. The backed original prefix
is the same in both variants. The narrow placement uses the frozen
visit-count choice after the normalization fence. The wide profile
also evaluates the six-middle-tile placement as a forced comparator.

## Schedules and address reservations

The fully fenced control starts Q/K work and score accumulation after
all QKV stores. The open variant permits Q/K work when its tile has
all panels, and score work when the last QKV weight group frees the
three unused RHS panels. The protected variant starts the consumer
only after the original row-zero QKV tile is complete, with the same
availability check on the address range for score work. For each
variant, both Q-first and K-first postprocessing and the three usual
fixed dispatch priorities are compared. The first score of an early
head requires all its K/V rows, even if other V panels remain live.

The score scratch in the overlapping variants occupies the part of
the RHS range released by the final group. The trace checks that the
final RHS loads fit below that range. Three padded FP32 score panels
and one quotient return slot occupy a nonoverlapping result interval
next to the live normalized input and ordinary QKV return buffers.
The Q/K staging window is also reserved. Score and query panels are
retired before the next group reuses those addresses. Both arenas
stay within 2 MiB. This schedule needs neither a second matrix engine
nor a second port for a simultaneous native argument access.

## Results

Preserve the raw skip and first complete row-zero QKV deadlines
from the previously fastest backed QKV calendar. Rank qualified
schedules by final attention output, while also protecting the
first complete attention tile of the best qualified backed control.
With that contract the best schedules use K-first postprocessing
and the protected start.

| DMA B/tick | QKV input placement | Raw skip | First full QKV | First full attention tile | Final attention |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Backed | 1,199,112 | 2,223,099 | 3,500,852 | 3,525,812 |
| 32 | Reclaimed result | 1,199,112 | 2,082,171 | 3,317,300 | 3,342,260 |
| 256 | Backed | 495,324 | 1,047,069 | 1,510,315 | 1,520,155 |

At 32 B/tick the placements differ by 183,552 modeled ticks
through the quotient (5.21%). The earliest three-head group on
the selected reclaimed schedule completes at 2,649,915, before
the last QKV store at 2,677,499. The first complete 64-row tile
arrives later at 3,317,300. The reclaimed schedule reserves
2,071,296 B in the result arena versus 2,065,408 B for backed
and keeps the 2,064,384 B argument reservation. The fully fenced
reclaimed case completes at 3,387,775, so protecting the first
QKV deadline still leaves a useful overlap in this model.

If first QKV may be delayed, the best open narrow reclaimed
schedule finishes at 3,295,412 but produces first QKV at
2,576,891, later than the original 2,223,099 limit. The wide
forced-reclaimed placement also fails that profile's first-QKV
limit in the priced menu and is slower than the matched backed
schedule. The static reuse rule selects no placement at that
rate. The results end at the quotient stores and exclude the
attention output projection, later layers and whole-request
speed. They concern the stated shared service and dependency
graph rather than a device measurement.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-attention-consumer-20261220).

```sh
python3 scripts/check_sana_attention_consumer.py --ports narrow --output /tmp/sana-attention-narrow.json
python3 scripts/check_sana_attention_consumer.py --ports wide --output /tmp/sana-attention-wide.json
```

[Hosted run 50672049096](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50672049096)
produced the [narrow](narrow.json.gz) and [wide](wide.json.gz)
replays with every policy, both comparisons, arena reservations
and archive digests. [Initial run 50671906899](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50671906899)
used only the fully fenced and open comparisons; it exposed the
need to retain the original first-QKV deadline.
