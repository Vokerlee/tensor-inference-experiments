# Finite service for the executed packed-component control

The two-product control now has an explicit finite return/update protocol.
Replaying all existing current decoder headers reduces strict postprocessing
service opportunities by 2.58% with shared conversion resources or 3.61% with
separate converters. Raw-prefix read/write edges fall 40.37%. These are declared
finite witnesses; they do not measure accelerator clocks or energy.

## Protocol and numerical checks

A two-piece complex orbit directly updates its real and imaginary typed cells.
Each packet pays source scaling, weight scaling, state access/addition,
conversion and writeback. Zero results still receive descriptors and retire
their cells. They save the physical array return only when the source support
declares no issue. Two-piece updates require no raw-product prefix.

Three-product fallbacks keep the two prefix planes, ownership dependencies and
recombination. Their declared sign selects either the signed-sum or signed-
difference reconstruction; equal operation counts alone do not ensure correct
values. Physical forms may change across K groups while logical real/imaginary
planes and K versions remain fixed. Per-cell locks prevent lost updates.

Independent INT32 four-product targets and serial typed recurrences match every
scheduled FP32/FP16/BF16 word for mixed forms, both signs, zeros and both explicit
initialization and first-write controls. First-write remains a separate control;
the complete current replay below uses explicit initialization. An independent
trace auditor imports neither scheduler nor receiver. It checks ordered arrivals,
one stage per packet per slot, port capacities, prefix owners, typed-cell locks,
K versions, queue occupancy, complete retirement, work and reserved bytes.

The final scoped regression passes **1,694 tests**, with two existing dependency
warnings. An additional 36 comparisons against the pre-change scheduler preserve
its complete default result dictionaries and traces, including serialized zero
counters. [Compatibility and final test scope](statistics/2026-12-08-component-service-compatibility/README.md)
are retained separately from the earlier profile execution.

## Complete current replay

The input is the [already executed same-word decoder campaign](2026-12-08-packed-components-receiver.md),
not a new neural forward. Every one of its 591 headers per case, all 24 layers
and all output panels is covered: 1,608 panel dispatches and 16,080 column/update
program instances across the two resource conditions. There are 76 unique update
programs. Identical programs reuse an independently audited trace result, and
their work is charged again on every dispatch. Inputs and trace hashes are kept;
large traces and tensors are not archived.

Both conditions declare four row engines, four 128-lane arithmetic operations
per opportunity, a 32-packet queue, independent 1R1W state/prefix ports and unit
stage latency with same-slot state/tag forwarding. Conversion either shares
the arithmetic pool or uses two dedicated vector opportunities. Each column's
updates drain before its literal inverse executes; columns do not overlap.
The same fixed cohorts, explicit initialization and inverse work are retained.

| Complete fixed-R16 scope | Original fixed minus | Packed components |
|---|---:|---:|
| Physical array/ordinary-return vectors | 639,216 | 577,696 |
| Logical packets, including synthesized zeros | 701,040 | 639,520 |
| Raw-prefix read bytes | 234,086,400 | 139,591,680 |
| Raw-prefix write bytes | 156,057,600 | 93,061,120 |
| Typed-state update reads, valid bytes | 140,451,840 | 140,451,840 |
| Typed-state update writes, valid bytes | 140,451,840 | 140,451,840 |
| Shared-conversion strict service opportunities | 2,447,432 | 2,384,216 |
| Separate-conversion strict service opportunities | 2,336,476 | 2,252,092 |

The 9.62% reduction in physical returns becomes a smaller reduction in the
strict service witness because initialization, coordinate conversions and the
inverse remain unchanged. The two conditions have different hardware resources;
compare each original/packed pair within its own condition.

Full 128-FP32 return payloads, queue/register/descriptor capacity and fallback
prefixes are paid even for N tails. Packed mode descriptors remain in the
argument inventory. Finite update demands fit the existing joint reservations
at these recorded cohorts, with two separate 2 MiB argument/result budgets.
Version/control reservations remain conservative. This does not prove SRAM-bank
realization, tag circuits, input producer ports or a complete accelerator schedule.

## Interpretation and limits

This closes a finite update-service gate for the established real embedding.
It supplies a stronger fixed control, not a new identity, quantizer or proven
PhD novelty. Current activation codes, weight codes, layer paths and final
quality remain inherited from the numerical campaign.

Prefix-edge savings can matter to data movement, but valid array MAC work and
useful requested weight payload increase in the preceding experiment. Packing,
source transforms/observation/encoding, source and weight delivery, final bias
and retirement remain additional costs. Return bytes, valid state bytes and
raw-prefix transactions are different edges; avoid double counting or assigning
them one unverified energy price. No model energy, speedup or joules are claimed.

The larger R92/R97 inventory/context projections remain separate. This replay
does not execute new cohorts or prove that removing every prefix reservation is
valid for arbitrary prepared supports. Mixed layers retain their fallback prefix.

The profile peaks at 325,750,784 bytes and the final full tests at 1,691,877,376
bytes under the 3 GiB/no-swap/CPU-2 guard. All memory high/max/OOM counters are
zero. No new checkpoint, capture or output tensor archive is created.

[Complete statistics](statistics/2026-12-08-packed-component-service/README.md)
include all programs, dispatch references, budgets and an independent rebuild of
every header-to-program link and aggregate, with 24 historical source-hash checks.

## Reproduction

Run `scripts/profile_packed_component_service.py` on the compressed current
campaign at `reports/statistics/2026-12-08-packed-components-receiver/results/packed-receiver-current24-20261208/report.json.gz`,
with a fresh `--output` under `results`. Both resource conditions and all current
cases run by default. This command accepts the archive directly, needs no tensor
capture or model loading, and requires a clean committed source tree for provenance.
