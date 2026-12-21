# Attention and token selection

[Transfer](../transfer.md) · [Reading order](../README.md#reading-order) · [Cross-references by day](../../catalogue/README.md)

**Finding.** Keeping SANA normalized rows for QKV can save repeated work. One wide-DMA comparison saved 448 modeled ticks while increasing reserved result storage from 333,312 to 2,095,872 B.

**Limit.** The retained prefix stays reserved throughout QKV. Compare alternative ways to regenerate the same inputs before reserving it.

**Evidence.** [sana retained qkv](../../statistics/2026-12-20-sana-retained-qkv/README.md) · [sana qkv stat rematerialization](../../statistics/2026-12-20-sana-qkv-stat-rematerialization/README.md)

## Records

Choose the role first. The most useful entry points are marked P1. Historical labels are provisional.

| Role | Collection | Reading priorities |
|---|---|---|
| foundation | [Attention and token selection](attention/foundation-all.md) | P2, P3 |
| application | [Attention and token selection](attention/application-all.md) | P1, P2, P3 |
| case | [additional studies · 2026-11-24 to 2026-12-20 (1)](attention/case-other-1.md) | P2, P3 |
| case | [additional studies · 2026-12-20 to 2026-12-20 (2)](attention/case-other-2.md) | P2 |
| case | [qkv](attention/case-qkv.md) | P2, P3 |
| artifact | [Attention and token selection](attention/artifact-all.md) | P4 |
