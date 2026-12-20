# Exact top-k through an existing narrow score stream

The [exact GEMM feedback replay](../2026-12-20-fp32-feedback-transport/README.md)
had to preserve every accumulator word. This replay changes the downstream
contract to ranking and delivery of five exact FP32 scores with their
indices. It checks which distinctions the selector still needs when a
second consumer already materializes a coarse view. It compares with
an exact streaming producer that drops scores as soon as they cease to be
eligible. A full FP32 materialization would be a weak baseline.

## Inputs and comparison

The two cohorts have 100 and 200 distinct images and the same original
1,000-class ConvNeXtV2 Tiny head. The captures and manifests come from the
[spatial precision](../2026-12-04-spatial-precision/README.md) and
[odd-width](../2026-12-04-spatial-odd-model-controls/README.md) archives.
The input to this replay is the final FP32 score vector, in class order.
Neither archive measures the arrival of partial GEMM rows.

The narrow branch has signed INT8 codes with fixed step 1/4, clipping and
round-to-nearest even. The scale, class order, and comparator policies are
identical across both cohorts. The coarse branch is required by the fixture
and generates 1,000 bytes for every policy. A late rank reader either asks
for global top-five or chooses among two disjoint supports (even and odd
class IDs), with global ranking available by merging the two results. Those
supports model a known family of late queries and do not occur in the
original classifier. The ranking contract orders by decreasing score and
then increasing class index. It returns the original score bits.

1. Direct exact maintains a bounded FP32 heap for each support.
2. Code-first exact uses the same heaps. Unequal codes settle comparisons
   while tied codes use the original score. It may read coarse codes for
   resident candidates from the already required view.
3. Deferred exact maintains the best five codes for each support and
   retains exact companions at or above the weakest surviving code. When
   that code increases, the lower bucket cannot reenter the top five. When
   the final code order is known, it refines the surviving ties.

The replay checks every support and the global merge against an independent
sort, including exact score words. It includes a same-code pair with
different top-five membership, repeated values and signed zero. An
all-in-one-cell fixture checks the capacity cost of deferring FP32 comparisons.
Each exact companion entry occupies 6 B. Deferred exact also reserves 5 B of
code keys per support. The peak covers live state after each input update,
with transient in-flight values, heap control and packet staging excluded
for all policies. The 256 B allocation quantizes state reservation to the
same granularity as the earlier feedback replay. It does not imply the
memory completes a read or a write each tick. Comparison counters charge
the exact-score comparisons performed by the implementations, including
final candidate sorting and the global merge in the two-support case.
Deferred code-bucket updates and exact comparison counts are different
operations. No timing is inferred from their sum.

## Bounded fallback

A fourth policy reserves the exact code-first heap space from the start
inside the same 256 B budget. Before admitting the next raw companion, it
checks whether that insertion fits after any newly obsolete bucket is
released. If it would overflow, the policy rebuilds the exact heaps from
the surviving candidates and feeds the current word. From then on it
uses exact code-first streaming. This allows 36 deferred companions for
one support and 31 for two supports after reserving the fallback heaps
and code keys. Rebuilding counts its FP32 comparisons, includes the
reserved heap working space, and needs no reread of dropped scores.
The same input-word staging assumed for all policies must hold the
current score while this work completes. A real port calendar must either
stall later input or reserve additional buffering for that interval.

## Results across both preserved cohorts

Each two-support row makes both late support queries and their global
merge available. The final work includes sorting both lists and merging
up to five entries. The table totals exact comparisons over all 300 rows.

| Receiver | Exact policy | FP32 comparisons during arrivals | FP32 comparisons after arrivals | Largest live selection state |
|---|---|---:|---:|---:|
| One support | Direct heap | 330,218 | 2,432 | 30 B |
| One support | Code-first heap | 15,388 | 275 | 30 B |
| One support | Deferred | 0 | 627 | 161 B |
| One support | Bounded deferred | 0 | 627 | 191 B |
| Two supports | Direct heap | 350,065 | 6,270 | 60 B |
| Two supports | Code-first heap | 25,052 | 970 | 60 B |
| Two supports | Deferred | 0 | 2,042 | 256 B |
| Two supports | Bounded deferred | 1,431 | 1,963 | 256 B |

All exact policies return the required order, identities and score
words. Ranking using the INT8 view alone changes the global order on
161/300 rows and changes 362/600 support-specific ordered lists. The
one-support bounded policy never falls back on the captured rows.
The two-support policy falls back on 3/100 and 14/200 rows. It changes
the maximum number of final FP32 comparisons from 12 (code-first) to
29. On the flat fixture, unbounded retention needs 6,010 B for two
supports. The guarded variant remains at 256 B and pays 86 FP32
comparisons to rebuild the exact heaps when class index 31 arrives.
Both exact heaps already fit in one beat without a guard.

This changes when the FP32 comparisons are needed, and how many the
tested selector performs. It does not improve the selection allocation
relative to the streaming exact control. The architecture decision
depends on whether comparisons during arrival contend with the producer,
whether the coarse stream already exists and how much work can be
deferred without missing the last receiver deadline. Neither the fixture
nor the archived model results price the code-selector issue rate,
heap state port, rebuild stall or downstream deadline.

## Reproduction

[Hosted replay 50648781774](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50648781774)
uses [snapshot/topk-feedback-bounded-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/c26139f9d45db332b8e9e34a486e20b8780af10a).
Both cohorts replay all policies and the synthetic flat control.
The exact artifact ledgers are [100 rows](rows-100.json.gz) and
[200 rows](rows-200.json.gz), including each 128-score packet's
comparison counts, capture hashes, peak reservation and fallback positions.

```sh
python3 scripts/topk_feedback_contract.py --capture \
    reports/statistics/2026-12-04-spatial-precision/results/spatial-pot100-20261204/native.npz \
    --output /tmp/topk100.json
python3 scripts/topk_feedback_contract.py --capture \
    reports/statistics/2026-12-04-spatial-odd-model-controls/results/spatial-direct-odd200-20261204/native.npz \
    --output /tmp/topk200.json
```
