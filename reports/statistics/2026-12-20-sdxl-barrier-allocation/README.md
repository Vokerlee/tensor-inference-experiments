# The SDXL spatial barrier makes retention a shared allocation

The [interior SDXL calendar](../2026-12-20-sdxl-shortcut-layer-calendar/README.md)
priced the shortcut and both main-path convolutions on the same matrix
array. Its local persistent allowance could not be reused across every
cohort at once. The second spatial GroupNorm requires all first-phase
contributions before allowing the second phase. This comparison allocates
persistent storage to a map-sized number of cohorts under that one fence.
It reuses the [native shape and dependency trace](../2026-12-01-decoder-source-consumers)
without inferring runtime arrival timestamps from operator IDs.

## Matched model

Use the 512×512 K512/N256 and 1024×1024 K256/N128 shape cuts. In each,
replicate the previously modeled interior 32×32 tile to cover the
map's number of rows. A single working slot executes these tiles one
at a time in each phase. Tile boundaries keep the conservative halo
and array reprogramming cost of the interior calendar. The model
does not exploit halo exchange, smaller edge footprints, or weight
reuse across tiles. Only the shortcut reservation is varied. Main-path
backing and the local working arenas are still charged as before.

Audit that every first-phase task completes by the fence and that
no second-phase task starts before it. Executing all first segments,
then all second segments, reproduces the per-tile work and timing
under a single working slot. Every retained raw or projected value
occupies its assigned persistent bytes at the common fence. The
budget comparison reserves their aggregate across the map instead
of allowing one per-tile quota to recycle there.

The finite menu includes the prior timed K512 candidates and adds
static early and retained row counts on a 256-row grid for both
shapes. Test both retained representations, both early source orders
and both late matrix orderings. Rates include the shared argument
port and the additional 256 B/tick shortcut reader under the same
DMA rate and allocations. The replay verifies every previous
32 B/tick K512 candidate's completion digest.

## Static comparison

At each aggregate budget, compare the best one-plan-per-tile
uniform assignment, the best fixed heterogeneous assignment, and
the best heterogeneous assignment restricted to late shortcut
projection. The latter still gets access to retained exact raw
values. Enumerate the nondominated pairs of persistent bytes and
completed time by repeated doubling of the single-tile menu.
Ignoring dominated states is safe because the serial phases and
the common capacity sum are additive in this model. An independent
enumeration of four tiles verifies the small frontier. The output
identifies the concrete tile assignments and the time on each side
of the fence. No data-dependent runtime controller is used.

A uniform reservation larger than the aggregate budget divided by
the tile count is excluded, even when it works on a single tile.
A mixed static allocation can avoid giving identical allowances
to all tiles when a candidate's storage cost is discrete. A
dedicated reader must improve the best mixed static witness
under the same budget to justify more investigation. Any
qualified gain is for replicated, one-slot interior calendars.
This comparison does not price the capacity, area, energy or
routing of a physical dedicated port.

## Results

The shared and dedicated argument readers give identical best elapsed
times at each tested map quota on both cuts. Examples at a 32 MiB
persistent budget follow. Times are the sums of audited tile phases.

| Shortcut | Cohorts | Best pooled | Best uniform | Best late-only pooled |
| --- | ---: | ---: | ---: | ---: |
| K512/N256 | 256 | 168,595,456 | 168,595,456 | 172,679,168 |
| K256/N128 | 1,024 | 218,808,320 | 220,094,464 | 225,886,208 |

On K512/N256 the best 32 MiB plan keeps 256 projected rows
in each cohort and projects all shortcut rows before the fence.
On K256/N128 the same map budget instead retains 256 projected
rows on 512 cohorts and retains none on the other 512.
Both sets project early. The best common per-cohort plan fits
no such discrete reservation at the same map budget. Pooling
saves 1,286,144 ticks against that uniform plan and 7,077,888
ticks (3.13%) against the strongest tested late-only allocation.
The K512 gain against late-only is 4,083,712 ticks (2.36%).
Across the full profiles, the smaller shape's 64 MiB reservation
makes it possible to give every cohort its first 64 KiB of
projected storage. That reservation alone consumes the entire
nominal capacity, so it is only a capacity ceiling.

Each pooled 32 MiB winner gains 1,286,144 ticks over its
own best zero-reservation plan. This gives a separate check on the
path needed to make pooling practical. The modeled calendars
already charge local result-port service. If a distinct global-memory
bridge adds a fully serialized write and read of the 32 MiB
persistent footprint, the same schedule can tolerate at most
1,286,143 such additional ticks and remain strictly faster than
the zero-reservation witness. This corresponds to about
52.18 B/tick of ideal aggregate service. At 32 B/tick that
unhidden bridge would consume 2,097,152 ticks and erase the
observed margin. This is a sensitivity bound for those schedules;
a different overlap or placement can change the outcome.

The exact static placement choice transfers between an isolated
matrix dependency and a natural main-path fence. It does not
supply evidence for a new reader port or a claim about elapsed
SDXL latency. A device comparison also needs the actual amount of
global memory available for retained values and the bridge share
under simultaneous traffic.

## Reproduction

[Hosted CPU run 50568099442](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50568099442)
produced [result.json](result.json) from the
[input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sdxl-barrier-allocation-20261220).
Each profile points to a per-tile calendar and its multiplicity
in the fixed allocation.

```sh
python3 scripts/sdxl_barrier_allocation.py --output /tmp/sdxl-barrier-allocation.json
```
