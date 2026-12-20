# A finite exact-regeneration feeder for SANA LayerNorm and QKV

[The LayerNorm-state replay](../2026-12-20-sana-qkv-stat-rematerialization/README.md)
showed a faster calendar if reconstruction service was free. Shared vector
service erased that margin. This comparison replaces the free step with
finite streaming preparation and gives the same pointwise engine to the
static storage control.

## Equal-resource comparison

Keep the original exact BF16 skips and replay the declared LayerNorm
arithmetic. Each row still uses its two binary32 statistics and the
original pointwise operation and rounding order. Numerical evidence
comes from the earlier reconstruction check with fixed dyadic
modulation. This study performs no new native-model output replay.

The feeder takes four rows at a time through two bounded staging slots.
The existing DMA and result ports pay raw or normalized transfer and
statistic reads. The existing 256 B/tick argument port pays every
destination write. The next reader cannot start its matrix program
before the tile is complete. A slot retires once its destination chunk
has been written. Reserve both slots and their statistic fields in
argument space in both arms. With the archived width and six-panel
weight group, the total argument reservation is 2,082,880 B.
The QKV tile order and one-tile reuse come from the
[fixed QKV argument retention comparison](../2026-12-20-sana-qkv-lease-reuse/README.md).

The new engine accepts 64, 128 or 256 elements per model tick, with
four pipeline stages for exact reconstruction. The stage count and
rate are architectural assumptions. Give the same engine to the storage
control for its LayerNorm affine step and allow both routes to offload
the existing rounded join and QKV casts. The original shared-vector
placement is also a control. Neither arm gains an extra memory port.
Preserve the raw skip at its original ownership boundary. Measure raw
export and first complete row-zero QKV tile separately from the final
Q/K output. Raw export measures availability to the later reader.

Use the 631,808 B compact result budget from the earlier free-epilogue
winner and the original 2 MiB limit. For each profile and budget compare
the anchors selected by the best archived storage plan, the archived
charged reconstruction and its free control where available. Compare
keeping no rows with filling the remaining reservation. Reproduce the
archived best shared-vector fused and free-epilogue traces before using
the distinct finite feeder. Also retain the stronger archived static
incumbents, including the
[boundary exchange](../2026-12-20-sana-qkv-boundary-exchange/README.md).
The new scheduling menu and the archived upper witnesses define the
scope of the comparison.

## Results

The table gives the best final output time at the 128-element/tick
rate. The prior column is the strongest recorded static completion
at the same result budget. The matched static column includes the new
pointwise engine. All times are model ticks.

| DMA B/tick | Result budget | Prior static | Matched static | Reconstruct | Reconstruct with both deadlines |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 631,808 B | 3,465,972 | 3,416,691 | 3,358,817 | 3,358,817 |
| 32 | 2 MiB | 2,800,358 | 2,809,982 | 2,749,691 | 2,749,691 |
| 256 | 631,808 B | 1,218,484 | 1,196,652 | 1,229,959 | No witness |
| 256 | 2 MiB | 1,218,484 | 1,196,652 | 1,210,918 | No witness |

On narrow DMA, all three feeder rates beat both static references
with the two deadlines. Near the full budget, the 128-element feeder
returns the raw skip at 1,165,322 versus 1,227,859 for the matched
static recipe and first completes row-zero QKV at 2,117,230 versus
2,177,794. The final gain is 60,291 ticks versus the matched
static plan and 50,667 versus the faster archived plan, whose
row-zero tile arrives at 2,168,422. The result covers the 64-element
feeder already, without locating a lower throughput threshold.
At 256 B/tick, even 256 elements/tick leaves reconstruction
slower than matched storage. The new pointwise engine improves the
static plan too, so comparing only against the old archive would
misrank the wide-profile design.

## Which change accounts for the gain?

At 128 elements/tick, freeze the selected reconstruction layout and
dispatch priority. Restore only the normalized backing write on
the existing DMA for every regenerated row, once upstream. This control
prices the avoided traffic and keeps the existing statistic preparation
and consumer reconstruction. It does not regenerate or use that duplicate
representation. At 631,808 B and 32 B/tick, restoring 1,933,056 B
moves final output from 3,358,817 to 3,419,202 ticks, erasing the
advantage over matched static storage. At 2 MiB, restoring 2,045,952 B
adds 18,643 ticks, leaving part of the advantage. Some additional
traffic overlaps existing work, and the unchanged reconstruction
layout is still different from the static plan.

Moving only reconstruction back onto the shared vector scheduler
at the same charged duration leaves both narrow completions unchanged.
Turning off all pointwise offload as well, while keeping the bounded
stream-to-vector-to-argument route and its charged shared-vector
duration, yields 3,359,073 and 2,757,215 ticks. The full-budget
route stays 43,143 ticks ahead of the best archived storage
route and meets both reader deadlines. The smaller budget stays
57,618 ticks ahead of the matched static plan. This locates most
of the narrow-profile advantage in data movement and bounded
staging. A dedicated arithmetic resource adds a smaller benefit
on these calendars. The routing-only wide variant remains slower
than storage.

The positive case uses a DMA bottleneck in the frozen SANA QKV cut.
It identifies a feeder with finite service and scratch that merits
a device-side validation in that setting. The schedule has one
modeled exclusive port per resource. Numerical validation of native
modulation, actual bank arbitration, power, and the timing of the
later skip computation are outside this comparison.

## Reproduction

```sh
python3 scripts/sana_qkv_feeder_threshold.py --ports narrow --lanes 128 --output result-narrow-128.json
```

Repeat for both DMA profiles and the three feeder rates. Add
`--ablation` at 128 elements/tick to repeat the two frozen-layout
checks.


The [results](result.json.gz) record the six main schedules from
[run 50610373138](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50610373138)
and the two attribution runs from
[50610613308](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50610613308).
The tested version is `snapshot/sana-qkv-feeder-threshold-20261220`.
