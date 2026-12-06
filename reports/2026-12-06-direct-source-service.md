# Direct-cache service: backing reads, delivery work and a no-cache control

An explicit banked cache preserves the source-word identities of all 72 saved
request cases. It exposes two limits of the earlier associative inventory:
LRU is not an optimal miss bound, and avoiding backing reads does not eliminate
the cost of delivering cached data. With the same already-resident source banks,
the additional cache has no source-delivery throughput advantage over direct
reads under this protocol. A possible energy advantage still needs component
prices and valid placement in the complete memory hierarchy.

## Declared protocol and charged state

The [parent inventory](2026-12-06-context-source-orders.md) supplies identical
ordered source requests. Backing storage is a hypothetical 128-bank SRAM with
1024 sixteen-bit rows per bank. A direct-mapped cache has 128 independent
single-port tag/data banks. For word address a, its bank is a mod 128, cache row
is floor(a/128) mod D, and tag is floor(a/(128D)); D is cache rows per bank.
This mapping is an explicit assumption, not the target im2col layout.

Each bank executes one combined tag/data probe. A hit delivers its word at the
end of that service phase. A miss takes two additional phases: source read into
a retained bank register, then cache fill and delivery from that register.
Different banks run independently, at most one delivered word per bank/phase.
Requests do not overlap and gather staging holds the full requested operand.
A transform/consumer may impose additional acknowledgement stalls between them.
These are declared service units, not measured hardware clocks or CPU times.

| Cache data words | Data bytes | Fixed tag bits/entry | Tag + valid bytes |
|---|---:|---:|---:|
|4096|8192|5|3072|
|16,384|32,768|3|8192|
|32,768|65,536|2|12,288|

Tag widths follow the full backing address capacity, even for small sources.
Gather staging is at most 2048 B for these raw requests and 1040 B for coded
requests; per-bank fetched values add 256 B. Source SRAM capacity is 256 KiB.
Macro rounding, address/control logic, routing, request queues and producer
implementation remain unpriced. These resources have not been placed alongside
weights and result state in the joint 2 MiB arenas.

## Stronger controls change the size of the gain

Examples retain weight-context-first order and eight output panels. All counts
are sixteen-bit words. Both formats feed the same proposed receiving K256.

| C | Cache words | BF16 direct-map reads | Coded direct-map reads | BF16 / coded associative-LRU reads |
|---|---:|---:|---:|---:|
|512|16,384|79,872|9360|147,456 /9360|
|512|32,768|18,432|9360|18,432 /9360|
|1024|16,384|952,320|51,424|294,912 /148,752|
|1024|32,768|159,744|18,720|294,912 /18,720|

Direct mapping has fewer reads than LRU in eight of the 72 cases. At C512 and
16,384 words, the raw-to-coded difference falls from 15.75× for LRU to about
8.53× for this direct-map control. At C1024 and 16,384 words, the raw mapping
instead has severe conflicts. Neither replacement/layout result is an
unavoidable lower bound. Padding/skewed raw layouts and other placement policies
remain relevant controls; source encoding changes both capacity and address
stride, and those effects must not be conflated.

## The additional cache does not improve delivery throughput here

If source is already resident in those same 128 independent read banks, a direct
source path can copy one queued word per bank into gather staging each phase.
For these nonoverlapping descriptors this attains the parent per-request
source-bank bound, assuming the same routing/staging and no producer writes.
No tag probe or fill is needed. The comparison is conditional on exactly that
source service contract, not all memory hierarchies.

| C, format | Cache words | Source steps without cache | Steps with direct cache |
|---|---:|---:|---:|
|512, BF16|16,384|8192|9440|
|512, coded|16,384|5184|5444|
|1024, BF16|32,768|16,384|18,880|
|1024, coded|32,768|10,496|11,020|

Every source word still causes a cache probe, including hits. Energy can improve
only if avoided backing reads repay these probes, fills, metadata/control and
extra registers. No component-energy estimate has been substituted for that
condition. Nor are these source-SRAM reads automatically 64 MiB general-memory
transfers: the earlier joint planner already retains cohort source locally.
Adding another cache without identifying a distinct memory level can needlessly
duplicate that state and displace weights.

## Verification and next comparison

An independent oracle reconstructs requests from matrix support and executes
per-bank probe/fetch/fill state machines. It verifies source-word tokens, exact
cache slots, retained miss registers, complete delivery, capacity, phase counts
and hashes. All 34,729,344 word deliveries and 455,906 declared service phases
pass. Nineteen combined tests include corruption rejection. The
[complete evidence](statistics/2026-12-06-direct-source-service/README.md) retains
both reports and every command/log; bulky event traces are regenerable.

This negative throughput control leaves a meaningful capacity interaction:
compact source can preserve more weights or larger spatial cohorts. Test that
interaction using the already allocated argument memory, strong raw layouts,
all transform/digit/output costs and source arrival lifetimes. The present
service witness is neither a new quantization algorithm nor a complete energy
or PhD-novelty result.
