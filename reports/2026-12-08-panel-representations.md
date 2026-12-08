# Prepared-row reuse after charging source and result buffers

The comparison now includes raw coordinates, raw columns, producer digit caches
and already-materialized INT8 controls under the same argument/result budgets.
Sharing preparation across N panels trades frontend work for result residency
and weight programming. These are standard blocking/bypass controls, not a new
quantizer or an established energy winner.

## Storage and action contract

All new plans use2MiB argument and2MiB result arenas, aligned K256/N128 shapes,
padded weight contexts, cold-start MRU and im2col outside arguments. INT8 K256
is a proposed matrix mode, distinct from existing FP8. Every product still
consumes256 input bytes and returns128 FP32 values/512 bytes. No additional
receiving GEMM selects a policy.

A four-coordinate raw column holds4RK codes and16R scale bytes. A single
coordinate retained for R rows holds RK codes and4R scale bytes. Their input
graphs use32 versus48 additions and32 versus64 source-value uses per window/
channel. B-panel sharing divides preparation work by B; array reads/returns
still repeat per panel. The old one-row stream receives no free panel reuse.
Raw scales remain live until the current coordinate's panel block drains.

Each active panel pays a complete six-plane receiver and4096-byte control
allowance. A512-byte retirement vector is shared; the producer additionally
pays a512-byte paired-result register. These are conservative serialized
capacity contracts, not demonstrated pipeline throughput.

The producer retains its2K digit staging, source encoding/header state and
returned metadata. A coordinate cache adds2RK digit slots,2R exponent bytes
and rounded storage for two presence bits per row. Explicit copying moves only
present digits. The stronger direct-fill graph writes both fixed slots at
generation and avoids the copy, retaining the staging reservation. All range,
normalization, digit, metadata, per-N epilogue and return work remains charged.
The bypass still needs a physical writer/port implementation.

Materialized raw INT8 already prepares once for every N panel. Its original
staged/argument-only alternatives, explicit preparation-column copy, available
4/64MiB staging allowance and single-panel receiver remain. Stage allowance
excludes other live graph data. New valid code-buffer reads are included for
all families. Logical accesses and physical memory transactions remain distinct.

## A representative tradeoff

For512×512, C512→O256, first minimize listed general-memory bytes, then programmed
weight bytes; code-buffer writes/reads break exact ties. This is a declared
count selector, not an energy optimum. All other plans/objectives are preserved.

| Conditional path | B | General MiB | Programmed code MiB | Input additions, billion | Code writes / reads, MiB | Matrix input+return MiB |
|---|---:|---:|---:|---:|---:|---:|
| Raw coordinate cache |2|459.03|416|1.6106 FP32|512 /1024|3072|
| Producer stream, one part |1|426.15|200|3.2212 INT16|2048 /1024|3072|
| Producer direct-fill cache, one part |2|405.71|416|1.6106 INT16|1024 /1024|3072|
| Producer direct-fill cache, two parts |2|405.71|416|1.6106 INT16|1024 /2048|6144|
| Materialized raw INT8 |1|944.22|688|1.0737 FP32|1024 /1536|3072|

At B2, producer coding saves53.32MiB of listed general traffic against the raw
coordinate witness at equal programming. It writes512MiB more code-buffer
data and adds source encoding, alignment, digit and metadata work. Its two-part
envelope doubles array interface payloads. General memory is on-chip here;
an off-chip energy price cannot be borrowed. FP32 and INT16 additions also need
separate prices.

Against its original one-part stream, direct-fill B2 halves transform work and
code-buffer writes and reduces general bytes by20.45MiB, but raises programming
from200 to416MiB. Larger N reuse cannot be chosen from compression or transforms
alone. The materialized row reflects this selector; it does not prove that every
materialized schedule loses. Raw post-transform quantization and producer-grid
transformation retain different numerical contracts. One/two-part envelopes are
conditional controls, not quality-equivalent whole-network measurements.

## Verification and implication

The final484 profiles contain2,544 frontier rows. The independent audit rebuilds
all1,338 new rows' aligned arenas, source extents, maximal weight slots, action
counts and444 chronological MRU/MIN cases. It checks1,206 materialized rows
against their historical parent and adds the missing code-buffer read edge.
The earlier372-profile copy-only run and its2,206 rows remain unchanged.

Thirty-six focused tests pass: old raw/producer compatibility, metadata/staging
separation, stage-budget inheritance, direct filling and seven corrupted
residency/transfer fields. [Complete statistics and provenance](statistics/2026-12-08-panel-representations/README.md)
retain both campaigns and every selector. Maximum successful scientific cgroup
peak is263,725,056 bytes under the3GiB/no-swap/CPU-2 guard; no high/max/OOM events
occur. No new model, product, capture or output tensor is generated.

This supplies a fairer cost gate for live representation selection. A subsequent
policy needs current digit-presence observations, a legal cache/receiver plan,
physical bank/queue service and matched whole-network quality. Configurable
transforms and buffer-aware hardware already have precedent in
[WinoGen](https://www.cse.cuhk.edu.hk/~byu/papers/C221-DAC2024-WinoGen.pdf);
neither an extra cache nor a mode bit alone establishes novelty.
