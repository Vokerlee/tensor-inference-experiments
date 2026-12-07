# Extra center admission is weak; compact retention needs a physical schedule

A complete source screen and twelve actual-weight LTX receiving checks do not
justify a more expensive center-search controller on these samples. A joint
carrier exactly preserves both existing source queries in ten bits rather than
twelve, but its storage benefit depends strongly on the retention baseline and
layout. Independently aligned row transfers do not improve in the tested cases.

## Fixed rule and exact representation

Reuse the [current-range endpoint policy](2026-12-07-endpoint-refinement.md),
with the same coarse scale, half-step query and degree-four limit. Write `b`
for the signed coarse byte, `z` for its zero point, and `C=128-z` for its center.
Under the declared containing FP32 divided-source contract, the full fine query
satisfies `q=2*(b+C)+r`, where `r` is -1, 0 or 1. This is a bounded arithmetic
property, not a guarantee for approximate reciprocal, FTZ or analog arithmetic.

Store `b+128` in eight bits and `r+1` in two, with the fourth residual code
reserved. Four lanes occupy five bytes. Pending coarse `z` is retained
independently of the final selected fine center. All 29,687,808 source values
across 336 entries/364 groups match direct coarse and fine arithmetic exactly.
No quantization grid, previous selected value or task trajectory is changed by
this lossless query representation.

The optional fourth candidate uses `center=2*C`. Its HIGH equals -1 when
`b<-64` or `b==-64,r==-1`; it equals +1 when `b>64` or `b==64,r>=0`, and zero
otherwise. One capped three-bit degree counter and byte-boundary tests suffice
for this candidate, without another header division. It is tried only after
the previous three candidates reject. Generic shifted slicing and affine
compensation are established mechanisms; this fixed candidate is not claimed
as a new integer identity or a validated energy optimization.

## Source opportunities are small

All rows and thresholds are inherited; no model-specific calibration is added.
The offline oracle sorts fine queries and checks fifteen extreme-pair windows,
covering every degree-four recoding with ternary HIGH and bounded centers.
Its purpose is to bound the remaining opportunity before designing hardware.

| Source role | Rows | Extra fine rows, cheap candidate | Further oracle admissions | Endpoint / cheap / oracle source SSE |
| --- | ---: | ---: | ---: | ---: |
| SANA post-F2 | 77,824 | 355 | 2,645 | 3,563,161.0003 / 3,560,529.0808 / 3,538,998.9219 |
| LTX attention output | 9,216 | 11 | 54 | 124.845993 / 124.749210 / 123.319225 |
| LTX last FFN | 36,864 | 2 | 16 | 16.806011 / 16.805977 / 16.805670 |

SANA's cheap candidate increases source HIGH entries from 27,887 to 29,228.
The FFN oracle changes only sixteen additional rows and barely changes source
SSE. This does not support a costly top-five/extrema implementation on this
cohort. The offline oracle is a feasibility bound, not a cost optimum or a
proposed free source observer.

## Receiving error can reverse source-error ordering

The same six pinned LTX weight tensors and twelve calls are replayed with
bounded FP32 retirement. Four new attention source rows and one FFN source row
are admitted within this subset. They change two call outputs. The independent
dense oracle verifies 196,608 final words and 7,864,320 integer words, all
product chains, metrics and correction counts; all six old policies reproduce.

| Receiving role, six calls | Endpoint SSE | Cheap-center SSE | Uniform affine9 SSE | Endpoint / cheap sparse steps |
| --- | ---: | ---: | ---: | ---: |
| Attention output | 214.577393 | 214.551278 | 135.313292 | 1,376 / 1,888 |
| Last FFN | 28.654060 | 28.654672 | 24.884862 | 80,192 / 80,320 |

For block0/step0 FFN, output SSE rises from 2.11547848 to 2.11609017 despite
the source SSE nonincrease. Changing the error direction can worsen the
receiving projection. Uniform affine9 remains stronger in pooled output error,
at different array/sparse service costs. These measurements do not support
selecting precision by source error alone.

LOW-array events, offset events and fixed 128-FP32 output vectors are unchanged
between endpoint and cheap-center policies. Removing a dense HIGH array pass
still leaves sparse gathers, compensation and merging to service; vector counts
are not hardware cycle or energy measurements.

## Compare matched retention, not only nominal bit widths

An always-retained carrier falls from twelve to ten bits: 384B to 320B for
K256, excluding headers. After admission, rejected rows can retain their final
coarse byte without any fine carrier. Implement both selective quarter12 and
joint10 serialized arenas under identical decisions, directory, byte-mode and
pending-zero headers. Every required coarse/fine query reconstructs exactly.

| Source role | Selective quarter12 arena | Selective joint10 arena | Reduction | Independently aligned row payload transfers, both |
| --- | ---: | ---: | ---: | ---: |
| SANA post-F2 | 19,445,360B | 18,901,968B | 2.79% | 85,693 |
| LTX attention output | 2,434,368B | 2,424,768B | 0.39% | 9,366 |
| LTX last FFN | 12,181,312B | 10,920,128B | 10.35% | 56,570 |

These arena sizes include actual serialized payloads, UINT32 row directories,
byte modes and pending coarse-zero headers. Common scales, final selected
centers, initial source staging and final LOW/HIGH materialization remain
additional costs. Direct final-format storage is another baseline; a retained
query carrier is not asserted optimal after the decision. Conditional retention
also needs a realizable allocation/lifetime schedule before it saves capacity.

With separate 256-byte alignment, the observed transfer counts are equal.
Contiguous packed byte lower bounds are retained in the data, but do not
establish bank/port service, throughput or energy savings. Do not infer a 16.67%
data-path energy reduction from nominal carrier bit widths.

## Prefix gating is limited to separable fine-specific work

Replay original value order at declared 64/128-value enable boundaries. Coarse
fallback can lock only after all four candidate degree counters exceed four.
Current-range headers are available before this replay; collecting them is a
separate required stage. Coarse normalization/encoding continues for every row.

| Source role | Fine-only values avoided, boundary64 | Boundary128 | Coarse values still required |
| --- | ---: | ---: | ---: |
| SANA post-F2 | 6,520,576 | 4,251,776 | 17,891,328 |
| LTX attention output | 1,456,256 | 957,312 | 2,359,296 |
| LTX last FFN | 1,335,744 | 874,880 | 9,437,184 |

The identical multiset can reject at different boundaries after permutation;
final extrema alone do not predict clock-gating opportunity. These counts apply
to fine-only queries/counters with suitable enables, not the whole source path,
array, physical cycles or total energy. They cannot be applied before the
current range is actually available.

The [immutable evidence capsule](statistics/2026-12-07-compact-query-retention/README.md)
preserves all group statistics, hashes, direct checks, oracle bounds, receiving
results, resource records and reproduction commands. All112 focused tests pass;
runs use a 200MiB/no-swap/one-CPU scope and live host-space guard. No new model,
full tensor archive, complete neural trajectory or hardware energy measurement
is introduced. More center candidates are parked; any next carrier proposal
must first demonstrate useful bank/port service against matched retention and
plain strong precision baselines.
