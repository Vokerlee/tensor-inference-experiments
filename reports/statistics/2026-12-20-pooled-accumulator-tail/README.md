# RAW accumulator tail overlap under two replay orders

The [earlier two-tier design](../../2026-12-04-pooled-accumulator-capacity.md)
already shares the fourth bank word across raw slabs. This replay asks
whether staggered release reduces required fast slots and whether pooling
beats a static placement that knows which panels will ever need a tail.
It uses the same [exact-state references](../2026-12-04-quad-accumulator/README.md)
and [arithmetic inputs](../2026-12-04-integer-partial-codec/README.md).

## Controls and outcomes

A slab has four FP32 N128 vectors. The first three 512-byte words are fixed.
The fourth is needed only in raw mode. Each update reads old state before
assigning a slot to new state. The terminal result leaves directly. A shared
slot remains occupied through its last read. A write lacking a free fast
slot puts the tail in backing; the next read charges another 512 bytes.
Every replay reconstructs the old state and compares it bitwise with a
separate ordered FP32 sum. Final FP32 and all nonterminal modes also match
the archive. There are 61,440 panel updates in each schedule at
each capacity policy. Both use a serial issue order,
sorted by group plus panel phase, then by panel. The staggered order
assigns phases 0–3 by panel index modulo four; it adds three logical rounds.

| Input | Cases per order | Peak fast slots, either order | Static per-panel tail slots |
|---|---:|---|---|
| Original | 24 | 0 in 18, 1 in 4, 2 in 2 | Matches the peak in every case |
| Nonbinary scale stress | 24 | 32 in 24 | 32 in every case |

At the measured peak capacity no case needs backing. With one fewer slot,
the 24 original cases issue 50 tail writes and 50 matching reads in the
aligned order, and 48 of each in the staggered order. The stress cases
issue 936 of each and 864 of each respectively. The 0-slot cases stay at
0 for this control. Changing order moves fallback traffic, while the peak
capacity stays unchanged.

In the original cases, fast reservation at the observed minimum ranges
from 49,664 to 50,689 bytes, including 16 bytes of descriptor per slab and
a fast free-slot bitmap. Fixed-address compact storage reserves 66,048
bytes and raw FP32 reserves 65,536 bytes. These figures exclude codec
staging, control ports, logic and backing reservation. Stress requires
66,052 fast bytes under the same accounting. The online allocator uses
only the current mode and free slots. Choosing its capacity from the
measured peak uses hindsight, so that peak is a workload bound and not an
online guarantee. The static control uses future panel eligibility and
the same access order. It ties the dynamic reservation on these samples.

## Consequence for architecture

This test gives no capacity reason to stagger these streams or to prefer
sharing over known per-panel placement. The raw panels in the original
capture already overlap enough to reach the static bound. The all-raw
control explains why the observed small pool cannot replace provision for
fallback. [Metadata conflicts](../../2026-12-04-accumulator-metadata-locality.md)
can also erase the traffic gain. The [full-row receiver
comparison](../../2026-12-04-full-row-accumulator.md) shows that conventional
FP16 can cross the same nominal row-tile boundary on a different operator
if its additional error is affordable. A further architecture comparison
requires an externally backed workload with different possible owners of
the RAW tail, an actual port/deadline constraint and a capacity boundary
that would change a legal dataflow. The constructed orders here establish
neither such a workload nor a hardware latency or energy result.

## Reproduction

[Hosted CPU run 50542802723](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50542802723)
checked out the immutable source recorded in [result.json](result.json).
The job log carries a self-verifying evidence capsule. The replay uses the
existing NumPy pin and reads the two retained archives.

```sh
python scripts/pooled_accumulator_tail.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --evidence reports/statistics/2026-12-04-quad-accumulator/quad-accumulator-20261204 \
    --output results/pooled-accumulator-tail
```
