# Two live ConvNeXt cohorts before backward

The [paired backward replay](../2026-12-20-convnext-dual-backward/README.md)
holds one activation cohort at a time. This test takes the first
two distinct 48-row cohorts (offsets 0 and 3) from the authenticated
ConvNeXt source and runs both arrival orders. Both forward phases
finish before either backward phase. Compare first-in and last-in
backward order, with the second upstream gradient released either
at the common forward fence or 512 ticks after it. Forward and
backward phases use the common matrix, vector and port services.
Both weight and input gradients remain in the model. The delayed
release is a controlled readiness fixture, not a measured training
gap.

At the common fence both activation sets are still live. The raw
records need 147,456 B. Even the archived exact packed slabs and
their directories need 113,216 B before temporary storage. With
only 58,584 B of activation memory there must be at least 88,872 B
of raw records or 54,632 B of packed representation outside it.
These are capacity lower bounds. Actual placements also pay
activation-slot staging, alignment and any decode scratch.

The first cohort can borrow free space before the second arrives.
Once it settles, the second is limited to the remaining capacity.
The joint peak checks both forward peaks, the shared lifetime and
the first backward's scratch while the other operand is still live.
The backing controls include raw spills, one packed and one raw
cohort, and partial backing of already packed slabs from both
cohorts. Packed offloads write and fetch the actual aligned slab
transactions. Their static placement uses the recorded slab sizes
to fill a resident byte budget, rather than assuming a worst-case
online compression guarantee. The addressed alternative pays both
SRAM endpoints and keeps separate result allocations for both
cohorts, sized to fit disjoint halves of the same 2 MiB result arena.
Moving an allocation by a whole-bank multiple keeps the full-port
bank conflicts of the addressed model. The argument workspace can
retire between the fixed phases. The composed replay rechecks the
per-cohort leases, gradient endpoints and all shared port orders.

Each exact mode uses the established forward retention and paid
single-context backward program. Candidate activation budgets
include three asymmetric splits and the cases where one packed
cohort stays fully resident. The finite menu ranks the strongest
DMA-backed or packed choice by final time, then admits alternate
placements only if **every** recorded output time on both cohorts
also meets that control. The telemetry covers first and final
forward outputs, weight gradients and input gradients. At the two
DMA rates the physical technology, layouts and port services other
than the backing rate remain fixed within each profile.

## Results

| DMA B/tick | Result / move B/tick | First backward | Best backing-based layout and ticks | Best protected layout and ticks |
| ---: | --- | --- | --- | --- |
| 4 | 256 / 16 | Either | Pack both and spill slabs, 50,726 | Move raw overflow of both to result SRAM, 27,844 |
| 4 | 32 / 64 | First arrival | Pack both and spill slabs, 60,521 | Move first to result SRAM and keep second packed, 58,135 |
| 4 | 32 / 64 | Last arrival | Pack both and spill slabs, 60,521 | Keep first packed and move second to result SRAM, 57,956 |
| 16 | 256 / 16 | Either | Back raw overflow of both, 26,748 | Back raw overflow of both, 26,748 |
| 16 | 32 / 64 | Either | Back raw overflow of both, 53,004 | Back raw overflow of both, 53,004 |

Times are model ticks for the paired forward and backward cut.
Both arrival orders give the same rankings and times. The 512-tick
release lag for the second backward phase is hidden by the fixed
first backward phase in these cases. No timing benefit is attributed
to that lag.

At DMA 4 B/tick and a wide result port, the raw-to-result layout
moves 59,392 B from the first activation cohort and 29,696 B
from the second, retaining the remaining 58,368 B at peak.
The strongest backing-only control instead packs both, spills
56,448 B of slabs in total, and peaks at 58,240 B. The local
plan is faster despite moving more bytes because those bytes
use the addressed result path instead of slow DMA. The tested
selection lowers paired finish by 22,882 ticks (45.1%). This
gap requires the specified slow DMA and the simultaneous
retention of both cohorts.

At narrow result service the protected plan keeps the cohort
that goes backward **second** packed in the activation arena.
Only the cohort consumed first uses the result bridge. Both
alternatives retain a small final-time advantage over backing
the packed overflow. With DMA 16 B/tick, the static raw
backing choice wins in both result profiles. A larger live
working set therefore does not determine the preferred
representation independently of the bank service and the
reader order. The results are conditional on two packed-size
fixtures, the enumerated static menus and controlled release
ordering. No end-to-end training performance is measured.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/convnext-overlapping-retention-20261220).

```sh
python3 scripts/check_convnext_overlapping_retention.py --dma 4 --output /tmp/convnext-overlap-4.json
python3 scripts/check_convnext_overlapping_retention.py --dma 16 --output /tmp/convnext-overlap-16.json
```

Add `--reverse` for swapped source arrivals.
[Hosted run 50674316772](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50674316772)
produced the four [forward](forward-4.json.gz),
[reverse](reverse-4.json.gz), [faster-DMA forward](forward-16.json.gz)
and [faster-DMA reverse](reverse-16.json.gz) comparisons.
