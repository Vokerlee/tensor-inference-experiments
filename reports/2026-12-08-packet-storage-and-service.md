# Exact activation packets: transport, service and finite-buffer limits

An executable packet codec now preserves current affine9 activation codes,
scales, zero points and optional floating offsets. Decoded header-window
packets actually feed every modified final-FFN projection in the existing
two-step SANA request. All historical native and modified source/output/grid,
prediction, state and final-latent identity gates pass. This adds an exact
storage/receiver component, rather than a new approximation or quality result.

The main finding is conditional: fewer encoded bytes or array vectors need not
reduce physical transactions or the limiting service demand. Current packet
lengths can also cross buffer-capacity thresholds and remove repeated weight
loads, but metadata placement and stronger fixed controls can erase that gain.
A stronger weight-stationary schedule removes the batch-reload advantage for
these complete SANA shapes. Neither experiment measures accelerator energy
or chip time.

## Executed codec and numerical scope

The representation is the [previous byte-window decomposition](2026-12-08-affine9-byte-windows.md).
Each context holds at most 128 rows and 256 valid K elements. A compact context
header occupies 8 bytes; a window row stores an 8-byte scale/zero-point/mode/count
header, signed-byte LOW values, and indexed or bitmap HIGH values. Optional
floating restoration adds 4 bytes per row. Indexed records include signs when
required; ternary bitmaps reserve two bits per lane. Canonical decoding rejects
invalid control words, lengths, indices, padding and unused bits.

The strong storage baseline packs unsigned9 codes with a 6-byte row header.
All eight fixed thresholds 0/1/2/4/8/16/32/64 are preserved for both binary and
current-header window families. These offline comparisons are not an already
deployed AUTO controller. Only header/limit8 is forwarded in the complete-model
packet execution; all 17 formats are roundtripped as code/metadata controls.

The frozen campaign checks 55,488 compact packets and 1,157,283,840 code words.
The complete SANA sweep checks all 5,376 contexts, 91,392 compact control records
and 165,150,720 distinct source-code positions across 56 projections. Full row
lengths, component byte counts and packet fingerprints persist; source tensor
and packet payload arrays do not. Uniform/header8 aligned controls are also
decoded at each 64/128/256-byte alignment.

The complete model still differs from its original native result by 2.7996%
relative latent L2, exactly as the previous A9 path. No VAE or additional prompt
is evaluated here. Exact preservation of the A9 result does not establish that
this approximation meets a downstream generation-quality target.

## Actual packet sizes and transfer granularity

These are complete ordinary SANA totals before N-panel replay:

| Storage control | Compact bytes | Continuous 256-byte transfers | Individually aligned-row transfers |
|---|---:|---:|---:|
| Packed uniform9 | 189,966,336 | 747,264 | 1,324,288 |
| Binary/limit16 | 184,049,491 | 721,683 | 1,324,288 |
| Header/limit8 | 180,183,484 | 706,500 | 1,324,288 |

Header8 saves 2.10% of continuous transfers against binary16, but **zero**
individually aligned transfers. Read counts repeat over nine N128 panels in
the declared uncached-source path. The hypothetical SRAM transaction width
is independent of the array ingress width. Neither interface is inferred from
the other.

The frozen SANA sample has only 16 rows per call; its weight-reuse opportunity
differs materially from the complete 1,024-row matrix. Frozen LTX attention
benefits modestly, while LTX FFN header8 has more compact bytes and continuous
transfers than binary16. Keep these scopes and unfavorable cases separate.

## Paid service and loop-nest comparison

The complete service campaign preserves 491,520 cases over 192 matrix scopes,
160 declared configurations and all 16 binary/header threshold controls.
Generic capacities are 1/4 MiB. Result-memory transfer widths 256/512 bytes
are independent of the 256-byte argument transaction. Each array return is
always 128 FP32 scalars; it is not silently narrowed with the input format.

Source-stationary MKN retains all N partials for an M128 tile and reloads weight
banks per M tile. Weight-stationary NKM retains all M partials for a capacity-
limited N tile and repeats source loads/quantization across N tiles. Encoded
producer storage requires a compatible exclusive consumer; it cannot overwrite
BF16 data used by another consumer. Local W ports and retirement before result
memory are explicit additional hardware variants with declared reservations.

Demand includes argument reads/writes, weight loads, sparse W-row service,
intermediate result reads/writes, scalar/vector epilogues, formatting and live
observers. Materialized sparse HIGH still produces a result: replacing its
array multiplication does not automatically remove result-memory work.

For complete SANA, 18/160 configurations improve the best fixed binary floor.
The maximum reduction of the sum of per-matrix floors is 12.8725%, attained
with four local W ports, eight vector units, fused retirement and separate
read/write ports. These are optimistic resource floors, **not speedups**.
The shared-port/materialized baseline does not improve. Frozen SANA's maximum
ordinary reduction is only 0.258%; LTX attention is below 0.935%, and LTX FFN
below 0.025%. More complete scheduling, banks, arbitration, codec circuits and
fill/drain can only add constraints to these stated floors.

The original v1 screen incorrectly couples the chosen result-transfer width
to the argument width. It remains archived as an explicit sensitivity case;
v2 separates the widths, and the complete screen additionally replaces the
two full-model controls with all thresholds. Do not mix their denominators.

## Byte-aware consecutive batches and metadata counterexamples

A separate capacity prototype admits maximal consecutive M128 source blocks
using their current encoded lengths. For one N128 panel, all padded K256 weight
banks remain resident; the source batch spans full K. FP32 accumulated outputs
and two M128 LOW/HIGH scratch planes must fit independent result storage.
Already encoded GENERAL sources are reread for every N panel. The algorithm
does not reorder blocks or predict future activations.

The 559,776-case screen sweeps ARG from 1 to 4 MiB in 64-KiB steps, independent
4-MiB RESULT, both layouts, and source/weight metadata placement. A separate
256-KiB metadata store is explicitly additional hardware, with its peak
reservation retained. Weight metadata is displaced, never discarded.

Of 576 fully comparable configurations, 40 reduce weight-reload payload against
the best fixed binary or packed-uniform baseline. The largest reduction is
49.55%, arising from a batch-capacity threshold. Row-aligned configurations
provide no incremental reload benefit. Some stream configurations also lose
their apparent advantage when metadata moves out of ARG: a slightly stronger
baseline fits the same number of rows.

Weight-load reduction is not the final objective. Including source bytes and
all weight/source metadata, the best declared ingress-payload reduction is
26.39%, confined to a capacity-sensitive stream configuration. The score is
`source_argument_bytes + source_side_bytes + weight_payload_bytes * 33792/32768`,
minimized independently over each format family within the same configuration. This count
still excludes sparse-row/array service, return traffic, metadata ports,
banking, observer and codec circuitry. It does not establish a realizable
joint improvement. The complete curve is preserved rather than selecting one
capacity as representative hardware.

### Stronger loop order rejects the apparent batch advantage

All M=1,024 FP32 partials for one N128 panel occupy 524,288 bytes; with the
same two scratch planes, 655,360 bytes fit the declared 4-MiB RESULT budget.
A K/N/M weight-stationary traversal can therefore retain one K256/N128 weight
bank and process **all** M128 source blocks before replacing it. The same
source format is replayed over nine N panels, exactly as in the all-K batch
schedule. Each weight bank loads once, irrespective of the activation-batch
capacity. A conservative common bound needs only 99,584 ARG bytes and 2,056
side bytes; both fit every screened budget.

The [independent comparison](statistics/2026-12-08-packet-batch-dominance/README.md)
checks all 56 shapes and 9,792 fully comparable format/configuration aggregates.
All are weakly dominated in source replay and weight-reload payload; 8,961
have strictly more weight-load payload. Thus the 40 apparent capacity wins
and the 26.39% selected ingress reduction above are **not advantages over a
strong memory-schedule baseline**. They compare two implementations of a
weaker traversal. Preserve the measurements, but reject this batch-reload
mechanism as an incremental gain for the current SANA case.

The counterexample depends on all M partials fitting RESULT. Larger-M cases
or smaller result storage need a new blocked comparison. Banks, ports, array
weight programming and different result-retirement placements remain separate
hardware questions; this is a schedule/count counterexample, not a chip result.

Generic byte packing, compression-aware buffering and output-stationary reuse
are established, including [ZFPe](https://www.mdpi.com/2079-9292/11/6/858).
Shifted bit slices and compensation also have direct precedent in
[Panacea](https://arxiv.org/abs/2412.10059v1). This experiment makes no novelty
claim for those mechanisms or for maximal-prefix admission. A contribution
would require a specified policy/physical mechanism that improves strong
comparators under a complete cost and quality contract.

## Evidence and reproduction

- [Complete packet/code/trajectory statistics](statistics/2026-12-08-byte-window-packets/README.md).
- [All service screens and independent audit](statistics/2026-12-08-packet-service-floors/README.md).
- [All batch reservations, capacity curves and resource/test records](statistics/2026-12-08-packet-batch-admission/README.md).
- [Stronger weight-stationary counterexample](statistics/2026-12-08-packet-batch-dominance/README.md).

Executed clean source commits and their ancestry are retained by the immutable
`snapshot/packet-service-source-2026-12-08` tag. The service/batch screens read
statistics only and use no checkpoints or model execution. Restore their
original `results/` parents from the capsules before replaying:

```sh
python scripts/probe_packet_service_floor.py --packets results/byte-window-source-packets-20261208 --full results/byte-window-packet-full-sweep-sana-20261208 --binary results/byte-window-sana-binary16-trajectory-20261208 --output results/packet-service-replay
python scripts/probe_packet_batch_admission.py --full results/byte-window-packet-full-sweep-sana-20261208 --output results/packet-batch-replay
python scripts/audit_packet_layouts.py --full results/byte-window-packet-full-sweep-sana-20261208 --historical results/sana-ragged-trajectories-20261207 --floor results/packet-service-replay --output results/packet-audit-replay/report.json
```

The binary and historical trajectory parents are in the
[previous execution capsule](statistics/2026-12-08-affine9-byte-window-execution/README.md)
and the [ragged SANA study](2026-12-07-sana-ragged-affine.md).
Complete model replay additionally requires the already pinned local weights.
The aggregate audit independently checks byte conservation, transaction
rounding, all full context shapes, storage totals, historical identities,
service totals and threshold selection. It is not independent reconstruction
of every full-model quantization decision or a proof of hardware feasibility.

The combined regression suite passes 487 tests; the additional weight-stationary
footprint test and four admission tests also pass. Corruption tests reject altered
lengths, component totals, transfers, resource floors and capacities. Ordered
admission is also checked against exhaustive partitions on small independent
cases. Large JSONL archives now stream validation and hashing, avoiding whole-
attachment decompression. No new model was downloaded or activation captured.
