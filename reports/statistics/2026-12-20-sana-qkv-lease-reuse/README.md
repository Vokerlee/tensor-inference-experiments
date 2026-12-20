# Keeping a QKV argument across weight groups

[ConvNeXt argument handoff](../2026-12-20-gradient-argument-handoff/README.md)
benefits from a second reader of an already staged exact argument.
The [SANA retained-QKV graph](../2026-12-20-sana-retained-qkv/README.md)
has a different late-reader contract. The residual is kept for its
skip, while several weight groups reread the same normalized QKV
rows. This experiment asks whether their argument lifetime can
cross a weight-group boundary and whether a second tile is worth
its cost in RHS residence.

## Matched calendars

Rebuild every published exact LayerNorm-to-QKV calendar in the
narrow and wide port profiles and verify its original completion
digest. Keep the 2 MiB argument and result budgets, raw residual,
normalization, fixed K reduction order, 128-row tile and all
Q, K and V outputs. The Q/K suffix still waits for the full
projection. The result and backing copies outside the argument
arena retain their existing accounting. A hit can bypass that copy's
read without advancing its lifetime or changing the skip.

Use the archived bulk calendar and a static control with progressive
RHS descriptors and a protected first issue. Within the progressive
controls, compare two fixed tile orders. Forward order reloads in
each group. Reversing every other group puts the preceding group's
last tile first. At a reversal, pair the same schedule with or
without reusing that already staged tile. With two argument slots,
pin the row-zero tile and use the working slot in forward or
alternating order. The extra slot is reserved inside the same
2 MiB footprint. Compare these candidates with a reload at the
correspondingly smaller RHS group width.

Keep the carried BF16 tile at its argument address until all
ordered uses have completed. Charge the exact reads avoided on result
SRAM or backing and retain all RHS bytes. Test first-tile completion
using all 27 outputs for the row-zero tile, so that delaying
those rows cannot appear as a free improvement to the tail.
Use the row-zero completion of the fastest reload control as the
matched comparison deadline. The three original static scheduling
priorities compete in every menu.

## The extra slot competes with weight residence

Each 128-row BF16 tile is 294,912 B. The argument arena admits
one tile with six weight panels, or two tiles with five panels.
There are eight row tiles and 27 weight panels. Thus the
one-tile route has five weight groups and the two-tile route
has six. The static reuse arithmetic is visible before a
schedule is simulated.

| Configuration | Groups | Resident hits across boundaries | Tile reads |
| --- | ---: | ---: | ---: |
| Six panels, reload | 5 | 0 | 40 |
| Six panels, reverse and reuse | 5 | 4 | 36 |
| Five panels, reload | 6 | 0 | 48 |
| Five panels, pin first tile | 6 | 5 | 43 |
| Five panels, pin and reverse | 6 | 10 | 38 |

The two-tile route has more hits and more reads than the
one-tile route. The source of those reads also matters. In
the narrow winning one-tile comparison, half the 1,179,648 B
removed would have been result-SRAM reads and half would
have been global backing reads. In the wide winning route,
all those bytes are backing reads. The total RHS transfer
remains 7,962,624 B in both comparisons.

## Final export and row-zero deadline

Each entry reports the best modeled export tick for its static
menu. The explicit deadline is the row-zero finish of the
best no-reuse menu in the same profile.

| Ports | Best reload | One tile, reverse and reuse | Two tiles, pin and reverse | Row-zero deadline |
| --- | ---: | ---: | ---: | ---: |
| Narrow | 2,825,177 | 2,807,517 | 2,831,275 | 2,193,241 |
| Wide | 1,222,584 | 1,218,484 | 1,220,277 | 1,026,104 |

The one-tile schedule saves 17,660 ticks in the narrow
profile and 4,100 ticks in the wide profile. Row zero
finishes at 2,175,581 and 1,022,004, respectively.
All tested two-tile schedules miss the matched deadline,
even when the wide profile shows an export improvement over
reloading. The matched narrow control that reverses without
reuse takes 2,826,971 ticks. Relative to that control,
reusing the existing argument saves 19,454 ticks. Thus
reordering alone supplies no timing advantage in the
best narrow control.

Compulsory resource work confirms which workload changes
when the tile survives. Its lower bounds still overlap
the feasible times. The schedule verifies the result
inside the finite menu without certifying a global optimum.
The other reader's original residual remains stored
throughout this comparison. The benefit is fewer physical
reads of the normalized rows and a better modeled timeline.

## Reproduction

[Recorded inventories, candidate timings and deadlines](result.json.gz)
from [hosted CPU replay 50603985079](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50603985079).
Tested source snapshot `snapshot/sana-qkv-lease-reuse-20261220`.

```sh
python3 scripts/sana_qkv_lease_reuse.py --ports narrow --output /tmp/sana-qkv-narrow.json
python3 scripts/sana_qkv_lease_reuse.py --ports wide --output /tmp/sana-qkv-wide.json
```
