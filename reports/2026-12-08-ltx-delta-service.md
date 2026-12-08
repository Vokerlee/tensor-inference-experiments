# Exact source deltas: capacity does not imply faster service

The [14.77% container saving](2026-12-08-ltx-code-deltas.md) survives stronger raw
compression, but a finite decoding model gives both slower and faster cases.
Keep it as a representation/control baseline; an unconditional throughput or
whole-energy improvement is unsupported.

## Explicit finite model

Reuse all 7,680 sixteen-row cohorts and their actual raw/delta container modes.
The model reads one 32-byte control block per cohort and 32-byte-aligned bodies.
It has ordered read, unpack, prefix and write stages. RAW8 bypasses unpacking;
PACKED/SPARSE formats cost 256 lane operations, including reconstruction of
zeros. Only delta rows need prefix additions. Compare a shared unpack/add unit
with separate stages; each intermediate queue holds at most sixteen rows.

Two decoded cohort slots are recycled only after backend consumption. Packed
cohort staging, unpacked intermediates, previous-code state and decoded slots
require at most 16,928 bytes under this layout, excluding miscellaneous control.
All 32 output panels consume each restored source cohort. Local writes use a
declared independent 256-byte port per abstract tick. This is a finite abstract
schedule, not a physical bank/port implementation.

Twenty-four cases vary read service at 32/64/128 bytes, unpacking at 32/128
values, prefix addition at 32/128 values, and shared/separate stages. Each is
replayed with hypothetical backend service ratios 1/5/10, rounded per cohort.
Weights, programming, output retirement and K accumulation are omitted on both
sides. Faster backend ratios would require matching physical ports and clock
domains; they are not claims about actual photonic or digital hardware.

## Representative conditional outcomes

The entries below are **candidate/baseline modeled completion time**; values
above one are slower. They are not CUDA measurements or target-chip cycles.

| Read B/tick; unpack/add values/tick; stages | Backend 1 | Backend 5 | Backend 10 |
|---|---:|---:|---:|
| 32; 128/128; separate | 0.999906 | 0.951048 | 0.881918 |
| 64; 128/32; separate | 1.000154 | 1.075590 | 1.492405 |
| 128; 128/32; shared | 1.000286 | 1.181799 | 1.966727 |

At the slower backend, source service largely fits behind matrix work; reducing
input containers mostly changes startup. With faster backend service, extra
unpacking and prefix work can dominate. A narrow read service and sufficiently
wide separate decoder retain a benefit in the first case. Format choice itself
matters: a delta can replace a baseline RAW8 bypass with an unpacked format.
Thus smaller packets can increase decoder work. All twenty-four cases and all
twelve calls are retained, not only favorable configurations.

## Keep products, bytes and energy separate

Compression-only decoding restores and multiplies all 122,880 rows. Across 32
panels, that is **3,932,160** ordinary products. The earlier **3,930,624** count
also skips 48 repeated-code rows through raw-result reuse. That needs separate
result state/control and is not implied by the input codec. Neither baseline
nor candidate gains additional matrix elision from nonzero deltas.

In this declared 32-byte-control layout, compressed source reads are 25,194,176
bytes versus 21,490,464, saving 3,703,712. This differs from minimal packed
capacity because both control formats cost one physical control read here.
Ordinary array input and output interfaces still carry 1,006,632,960 and
2,013,265,920 bytes respectively. These are distinct interface counts; assigning
equal energy per byte across them would be unjustified. Producer writes,
packing, weight movement, clocks and internal array activity are not measured.

## Verification and research consequence

An independent dependency-graph calculation checks 9,216 stage timestamps from
every case/call's first cohort, including RAW bypass and ordered delta stages.
The complete model preserves all per-call totals. It is not a circuit, energy
simulation, measured pipeline or full-network inference test.

The [complete evidence](statistics/2026-12-08-ltx-delta-service/README.md) includes
the executed prototype and verifier. Finite scheduling makes the cost visible,
but its rates and omitted services still require hardware evidence. No new
model, weights or tensor-output archive was downloaded or created.

Further work should target a representation or dataflow change that reduces
a significant **paid** boundary, or a demonstrated residency threshold, rather
than optimizing this known codec in isolation. Such a threshold cannot be
inferred by duplicating sampled rows or treating container capacity as energy.
