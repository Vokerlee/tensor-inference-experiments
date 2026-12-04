# Fixed bases with bounded fourth-word exceptions

The exact FP32 codec now supports a smaller fast-memory reservation without
whole-slab relocation. Three words per lane stay at each fixed slab address;
raw fallback puts only the fourth FP32 word in an exception slot. Two bounded
slot pools cover the all-raw worst case. This redistributes capacity between
memory tiers; total data reservation remains FP32-sized.

## Update and fallback protocol

One validated quad codec supplies the exact INT24 or raw FP32 representation
through a staging slab. A new raw state allocates the lowest free fast slot,
then the lowest free secondary slot. An existing raw state reuses its slot,
even if fast space later becomes available. Compact re-entry frees the slot.
Only the selected slab's base and exception word change; neighbors are not
relocated. A 16-byte descriptor retains mode, four grid exponents, a UINT32
slot index and three reserved bytes.

The number of fast and secondary slots sums to the slab count, guaranteeing
space when every state becomes raw. A smaller secondary pool would require
another explicit overflow path. No empirical exception-rate assumption is
used to discard values or guarantee correctness. Neither fixed-address
compression nor exception pools are claimed as new general mechanisms;
[LCP](https://www.cs.toronto.edu/~pekhimenko/Papers/LCP.pdf) is a direct prior
for the broader fixed-slot/exception/metadata-cache architecture.

## Capacity inventory

Each retained sample has 32 four-vector slabs and an uncompressed FP32 data
reservation of 65,536 bytes. The base occupies 49,152 bytes. Control adds 512
bytes, and a proposed bounded free-index stack plus two counts adds 136 bytes.

| Fast exception slots | Fast resident bytes before staging | Secondary reserved bytes | Fast reduction against FP32 data |
|---|---:|---:|---:|
| 0 | 49,800 | 16,384 | 24.011% |
| 2 | 50,824 | 15,360 | 22.449% |
| 4 | 51,848 | 14,336 | 20.886% |

Fast plus secondary reservation is 66,184 bytes in every case: more than the
65,536-byte raw data baseline because of control and allocator storage. One
codec staging slab adds another 2,064 bytes separately. Input/old-state/adder
buffers, allocator logic, port arbitration and pipeline state still require
design. The Python heap's execution cost is not a hardware implementation.

## Actual recurrence and independent checks

The experiment reuses 24 original samples and 24 synthetic nonbinary-rescale
stress cases with three fast-pool sizes, giving 144 cases. Every prefix is
computed from the actual decoded previous state with the original FP32 add
order. All 184,320 prefix slabs are checked. The independent audit uses sets
rather than the store's heap, compares final base/exception words to the
previous independently audited reference and verifies all tier accesses,
locations, free slots and occupancy histories. Unit tests additionally cover
free/reuse, compact re-entry, nonfinite payloads and repeated random updates.

Across the 24 original cases, zero fast slots sends 98,304 feedback bytes to
the secondary tier; two or four fast slots send none. All three have the same
92,110,848 data-feedback bytes across both tiers before metadata. Original
samples require at most two simultaneous exception words and eight total
allocations; they contain no deallocations. The pool is not sized from a
future maximum during execution.

The nonbinary stress makes every slab raw. With two fast slots, secondary
feedback reaches 28,753,920 bytes, while combined data traffic returns to the
122,683,392-byte FP32 baseline. Metadata and allocation add overhead. This
preserves correctness but may make the representation unfavorable. Tier costs
must be specified before claiming energy or performance benefit.

## Next boundary: real working sets and reuse

Four sampled rows do not establish whole-layer exception coverage or a
required accumulator spill. A local-capacity increase might change a legal
tiling schedule, but fewer row tiles do not automatically mean fewer weight
loads: the argument memory may retain RHS panels across tiles. Compare full
K retention, tiled accumulation and backing-memory feedback, charging both
operand reuse and state traffic. Current evidence demonstrates a lossless
placement component, not a verified whole-network optimization or novelty.

[All statistics and physical arrays](statistics/2026-12-04-pooled-accumulator/README.md)
are preserved, including all-raw controls. No model execution was needed.
