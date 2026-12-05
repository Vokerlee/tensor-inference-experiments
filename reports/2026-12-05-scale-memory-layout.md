# Live scale placement: bank conflicts, stronger mappings and cold metadata

A separate scale plane fixes one code-gather conflict but can introduce writer
conflicts. A fixed scale-address permutation is a stronger control than a naive
planar writer or one deferred-header register alone. Cold reads still include
metadata. These measured microcontracts close an attractive but incomplete
optimization argument; they do not establish a new PhD algorithm or energy win.
The [complete evidence](statistics/2026-12-05-scale-memory-layout/README.md)
preserves all controls and the independent replay.

## Proposed format

One prepared cell represents128 channel-contiguous INT8 values in64 packed
16-bit words and one16-bit scale. There are128 independently addressed16-bit
banks. The actual target's producer ordering is unconfirmed. This word-tag
study neither selects scales nor modifies numerical activation values.

For N cells, compare three mappings. Inline stores65 words per cell. Planar
stores all64N code words followed by N scale words. Fixed swizzle keeps code
words contiguous, aligns the scale plane to128 words, and permutes scale
addresses so each scale's bank is in the half opposite its cell's64 code banks.
Scale-bank selection is `64 * (1 - cell % 2) + (cell // 2) % 64` with separate
128-cell blocks. This is a fixed bijective mapping, not a learned or novel
quantization rule. Alignment and tail slots consume reservation.

Two adjacent inline cells use code addresses0–63 and65–128. Bank0 is needed
twice and bank64 is unused. Even when both scales are available elsewhere,
that128-word code gather needs two single-read-bank phases. In either planar
mapping the128 code words occupy all banks once. However, the cold pair has
130 words including scales: a128-word aggregate read bus still needs at least
two phases. Cached-scale results assume prior metadata availability and do not
pay for its prefetch, lookup or storage.

## Finite writer versus preloaded reader

A cell's64 code words issue atomically. Immediate writing completes its scale
before the next cell starts. The deferred alternative has one pending scale
register and attempts to combine it with the next cell's codes and scale;
otherwise it drains the pending scale alone. The prepared producer holds its
cell under backpressure. Ingress holds two cells. Periods1 and3, and aggregate
write budgets65,66 and128 words, are retained. The register needs a16-bit scale
and owner/address/valid control; its circuit cost is not measured. Completion
means all65 words are committed, visible after that phase.

At period1, the288-cell cohort gives:

| Mapping/writer | Word budget | Write phases | Words written | Reserved words |
|---|---:|---:|---:|---:|
| Inline, immediate | 65 | 288 | 18720 | 18720 |
| Planar, immediate | 65 | 432 | 18720 | 18720 |
| Planar, one deferred scale | 65 | 428 | 18720 | 18720 |
| Planar, one deferred scale | 66 | 288 | 18720 | 18720 |
| Fixed swizzle, immediate | 65 | 288 | 18720 | 18816 |

An extra word of bus allowance matters:64 codes plus two simultaneous scale
writes require66 slots. The65-slot deferred writer cannot assume that transfer.
The fixed mapping avoids the corresponding conflicts at65 slots but reserves
96 padding words here. A one-cell tail reserves256 words for65 useful words
under this deliberately padded swizzle. Padding is not written, but capacity
is charged. Neither mapping is globally optimal; immediate planar writing is
only one baseline, and other scale permutations/buffering can improve it.

The reader is tested separately after the entire source is committed. For144
adjacent pairs from that same288-cell allocation, cold reads require288 phases
and18720 words for all three mappings. With scales assumed cached, inline
still requires288 phases, while planar and fixed swizzle require144, all reading
18432 code words. Those numbers do not establish a sustainable combined
producer/reader/matrix rate. The producer emits one128-value cell per declared
period; it cannot provide a fresh256-value pair every period without reuse.
Concurrent shared1RW banks, cache/routing bandwidth, source layout conversion,
quantizer statistics, matrix/weight/result lifetimes and energy remain unpriced.

## Scope and reproducibility

The preserved [finite-feeder report](2026-12-05-finite-window-feeder.md) supplies
36/144/288 source cells for its hypothetical6x6 spatial cohorts. These are counts
from recorded decoder shapes, not new model behavior or temporal execution.
Additional counts1/3/65/129/257 exercise tails and bank wrap. All192 writer cases
and2784 cold/cached-scale reader pairs remain, including unfavorable cases.
The independent auditor checks45949 write phases/1439880 writes and4621 read
phases/357201 reads, reconstructing addresses without importing the model.
Thirty-three affected tests pass. All recorded read schedules meet their simple
word-count/per-bank service bound; this is not whole-pipeline optimality.

Native source011e9806 is public and clean. Its first audit passed trace checks
but failed constructing the final report because a report hash collided with
script-provenance keys. The failed log is preserved. Corrected source9ffb6f46
replays the unchanged native evidence successfully. Peak host RSS is below101MiB;
no additional model or tensor dataset was downloaded.

```sh
.venv/bin/python scripts/probe_scale_memory_layout.py \
  --feeder reports/statistics/2026-12-05-finite-window-feeder/finite-window-feeder-v2-20261205/report.json.gz \
  --output results/scale-layout-replay
.venv/bin/python scripts/audit_scale_memory_layout.py \
  --source results/scale-layout-replay/report.json \
  --output results/scale-layout-replay-audit
```

[OCP MX](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)
already permits separate scales; [CUTLASS](https://docs.nvidia.com/cutlass/4.8.0/media/docs/operators/tutorials/006_block_scaled_gemm.html)
already allows quantization to produce a consumer's swizzled scale layout.
Our128-element/16-bit-scale proposal is not the concrete32-element/E8M0 MX format,
and this fixed SRAM permutation is not the Blackwell layout. The useful finding
is the need to compare live production, cold metadata and strong mappings
together before crediting a compressed activation format with hardware savings.


## Strong concurrent-reader follow-up

[Finite packet lookahead](2026-12-05-scale-reader-lookahead.md) replays every
isolated pair unchanged, then allows a bounded number of packets in flight.
Two slots remove most serial cold-read overhead for all three mappings. The
isolated per-packet difference above is therefore not a sustained bandwidth
lower bound. Prior write/read results and their original evidence are unchanged.
