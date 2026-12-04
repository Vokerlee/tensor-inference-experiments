# Metadata locality determines whether exact feedback packing pays

A shared wide data port does not inherently erase the earlier codec's traffic
benefit. The decisive variable is metadata locality. A byte-preserving cache
replay of all 48 original/stress cases now checks 240 scenarios and retains
every backing-line transfer. Expanded working sets repeat existing records;
they do not measure additional model rows.

## Contract and checks

Each sampled case has 32 accumulator slabs and 16 control bytes per slab,
so all descriptors fit in one 512-byte line. The record cache implements
actual byte updates, read allocation, LRU, dirty eviction and explicit owner
flush. Every feedback read must return the preceding prefix's exact mode and
four binary grid exponents. Eight deduplicated trace arrays retain transfer
ordinal, direction and line index; independent closed-form counts agree.

Allocation conservatively fetches a backing line even on its first write.
The final reduction reads the old control but does not store a terminal
descriptor, because no subsequent feedback read exists. Dirty cached records
are then discarded. This is valid only for dead metadata. A different consumer
lifetime requires a different trace. Unit tests compare 2,000 random accesses
with independent uncached bytes, exercise conflicts and preserve padded tails.

## Results including data and metadata traffic

Original binary-scale samples are aggregated across 24 cases. Both rounding
variants are arithmetic controls, not independent prompts.

| Metadata working set / access | Cache data | Metadata bytes | Total feedback bytes | Reduction against FP32 |
|---|---:|---:|---:|---:|
| Sample, retained ownership | 512 B | 12,288 | 92,123,136 | 24.910% |
| Sample, flush every K step | 512 B | 970,752 | 93,081,600 | 24.129% |
| Eightfold repetition, sequential | 512 B | 7,766,016 | 744,652,800 | 24.129% |
| Eightfold repetition, interleaved conflicts | 512 B | 248,512,512 | 985,399,296 | −0.401% |
| Eightfold repetition, resident working set | 4 KiB | 98,304 | 736,985,088 | 24.910% |

The first two rows use a 122,683,392-byte uncompressed feedback baseline.
The other rows use eight times that inventory. In the resident cases only
initial line fetches reach backing memory; control updates remain in the
cache until they become dead. Sequential coalescing retains most savings
even when the metadata working set exceeds cache capacity. Conflict order
can eliminate them. Changing traversal can also alter weight/input reuse;
that cost is not simulated here.

The nonbinary-rescale stress still compresses no data. Its total feedback
traffic expands by 0.010% with resident control, 0.791% for owner-switched or
sequential cases, and 25.321% with interleaved conflicts. Caching repairs the
metadata-access assumption; it does not repair unsuitable arithmetic grids.

## Interpretation and limits

The data stream is inherited from the independently audited fixed-slab FP32
experiment. Cache data capacity is counted, but tags, LRU, valid/dirty bits,
record selection, ports, pipeline dependencies and actual SRAM energy are not
implemented hardware. Every reported byte is a modeled transfer; no hardware
cycles, latency, throughput or energy reduction is inferred.

Metadata caching is established memory-system practice. In particular,
[Linearly Compressed Pages](https://www.cs.toronto.edu/~pekhimenko/Papers/LCP.pdf)
already combines fixed compressed slots, exceptions, metadata caching and
explicit overflow handling. A new accumulator-specific contribution must
justify its arithmetic and dataflow costs against that prior architecture.

The next substantive boundary is accumulator lifetime. Near-core retention
can avoid SRAM feedback entirely. A smaller exact representation is useful
only if real working-set, ordering or port constraints create traffic worth
removing. These four selected rows neither establish such a full-layer
constraint nor certify the operand quantizer's full-network quality.

[Complete reports, byte checks and transfer traces](statistics/2026-12-04-accumulator-metadata-cache/README.md)
support reproduction without model weights, a new forward pass or a GPU.
