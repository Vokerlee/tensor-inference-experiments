# Reusing the residual and the LayerNorm state for SANA QKV

The [retained QKV comparison](../2026-12-20-sana-retained-qkv)
keeps the original BF16 residual for the subsequent skip and can
also retain the normalized rows through repeated reads by QKV
weight groups. This experiment asks whether the mandatory
LayerNorm statistics can replace the second representation. The
raw skip remains available at its existing address.

## Exact reconstruction contract

The installed block applies LayerNorm and timestep modulation
before the next QKV. Storing the binary32 mean and reciprocal
standard deviation takes eight bytes per row. Given the same
source, parameters and operation order, reapplying centering,
normalization and the affine operations reproduces the same
rounded operand. The incoming residual is left unchanged for its
other reader. The alternative repeats the complete LayerNorm
on each access and needs no saved state.

The numerical check uses twelve rows from four archived SANA
calls. It builds the residual using the declared gate product
and addition with BF16 rounding at both stages. The reference
LayerNorm reduces the row under a declared finite arithmetic,
then applies fixed dyadic modulation with the BF16 casts
preserved. The next block's modulation values are absent from
the capture. Serialization and each of five reapplications of
the FP32 parameters preserve the operands bitwise against that
reference. This checks exact reconstruction for the declared
arithmetic and does not regenerate native QKV values.

## Matched service model

All variants preserve the previous three upstream matrix
layouts, two shared-DMA profiles, 128-row QKV tiles, weight
groups and output order. Each layout can keep a prefix of
normalized rows in the result arena or leave the prefix empty.
The remaining rows are rematerialized from their already
backed exact residual. Saving statistics reserves the FP32
state and charges its writes and reads on the result port.
Recomputation with staged arguments writes and rereads the
in-place tile on the 256 B/tick argument port. The fused
mapping grants direct DMA-to-vector-to-argument delivery.
It still pays the same vector arithmetic. A free-epilogue
control removes that arithmetic and source staging while
retaining real setup and coefficient reads.

Calendars include existing raw spill, partial result service, vector
work, QKV argument and weight traffic, BF16 results and the same Q/K
suffix. Recorded inventories and exclusive port service are audited.
The original retained-QKV winner at each profile is independently
replayed from its archived choice, including the completion digest.
The model has no extra complete duplicate of the skip and no newly
scanned observer.

## Results

| Mapping | Narrow DMA, 32 B/tick | Wide DMA, 256 B/tick |
| --- | ---: | ---: |
| Retain normalized rows or spill them (prior static family) | 2,863,851 | 1,252,590 |
| Repeat LayerNorm | 3,097,327 | 1,331,471 |
| Save FP32 statistics and stage reconstructed rows | 3,007,318 | 1,307,824 |
| Save FP32 statistics and fuse reconstruction with delivery | 2,926,138 | 1,283,808 |
| Skip reconstruction service in the optimistic control | 2,804,368 | 1,238,255 |

Each entry is the best end-to-end model time in ticks for that
mapping. With real reconstruction service, the prior family also
wins at every tested peak result capacity. For each new calendar,
filter the prior profile's archived `candidates` to those with
`result_bytes` no greater than the new peak and take the minimum
`ticks`. The control with free reconstruction wins at nine
narrow and eight wide tested points by this test. At wide DMA,
its fastest schedule uses 631,808 B of result memory. With no
normalized-row retention, the corresponding fastest fused
schedule occupies the same peak and takes 1,373,039 ticks.
All variants fit the shared physical argument and result
capacities. The comparison covers the enumerated static menus.

Halving the coefficient state to four bytes by rounding both
parameters to BF16 changes all twelve checked operands, with
relative differences from 0.000528 to 0.004411. Two exceed
1/256 and none exceed 1/128. These are row-level comparisons
with the declared reference. The two thresholds are diagnostic
and carry no guarantee about native QKV or model output.

The mandatory statistics supply the information for exact
reconstruction. The available vector service determines whether
using that information improves a plan. At these profiles,
removing a normalized backing write and saving a resident
representation still leaves the repeated vector work on the
path to QKV. Retain the prior static family for this graph cut.
A fused delivery path warrants another comparison if the consumer
can absorb the reconstruction without using the shared vector
service budget. Ticks and capacity here refer to the scheduling
model.

## Reproduction

Run from the [input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-qkv-stat-rematerialization-20261220)
with the existing experiment requirements and archived inputs.

```sh
python3 scripts/sana_qkv_stat_rematerialization.py --output /tmp/sana-qkv-stat-rematerialization.json
```

[Hosted CPU run 50564756476](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50564756476)
produced [result.json](result.json). The archived predecessor
contains the [static candidates](../2026-12-20-sana-retained-qkv/result.json)
used in the same-capacity comparison.
