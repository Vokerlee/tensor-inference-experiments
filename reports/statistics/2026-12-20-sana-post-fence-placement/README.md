# Reusing the result arena after SANA normalization

The [LTX joint placement](../2026-12-20-ltx-ingress-result-cut/README.md)
changes how many patches can use each load of the weights. SANA has
a different dependency pattern. The residual is exported for a later
skip while the same normalized input rows have multiple QKV readers.
The [coupled SANA calendar](../2026-12-20-sana-qkv-coupled-transfer/README.md)
already pays both endpoints of each operand relocation. Its retained
version reserves space for the normalized input from the producer
phase onward. Here the strongest backed prefix publishes both the skip
and the normalized input as before. After the normalization fence
releases the producer scratch, the QKV phase can use those addresses
for selected copies of the normalized rows.

A fixed set of 128-row BF16 tiles is chosen before launch. The first
request for a selected tile pays DMA from backing into a disjoint
result range, then pays the local copy into the same argument address
that the raw route uses. Subsequent requests source the result copy.
Unselected tiles keep the backed route. Existing turn reuse in the
argument arena remains enabled. None of the eight tiles changes its
shape, precision, Q/K/V contractions or K order. The original skip
and backing stores remain live as in the control. At the end, the
same modeled normalization and export of Q and K are charged.

Each tile adds 294,912 B of storage. The existing two result slots
reserve 196,608 B, so the reclaimed phase can hold six tiles in
2 MiB. The audit checks the phase fence before the fill, the fill
before any read, disjoint cache and output ranges, and the unchanged
argument ownership barriers. The fill reserves DMA and result
service. A later source copy reserves the move link, result port and
argument port together. The paired choices reproduce the exact
completion hashes for the strongest backed prefix under all three
archived dispatch priorities. Schedules are compared on final export
while protecting the first full row-zero QKV and raw skip export.
The original retained-input menu remains a separate reference. The
new menu fixes the upstream backed prefix and tests six tile sets,
including the unchanged backed case.

## Results

| DMA B/tick | Move B/tick | Fill service | Best backed export | Best protected export | First full QKV, backed → chosen |
| ---: | ---: | --- | ---: | ---: | --- |
| 32 | 256 | Coupled | 2,855,035 | 2,676,091 | 2,223,099 → 2,083,323 |
| 32 | 256 | Serialized | 2,855,035 | 2,683,003 | 2,223,099 → 2,090,235 |
| 32 | 64 | Serialized | 2,855,035 | 2,786,683 | 2,223,099 → 2,176,635 |
| 256 | 256 | Coupled | 1,243,549 | 1,243,549 | 1,047,069 → 1,047,069 |

Times are model ticks. At 32 B/tick, all three winning choices
load tiles 1 through 6, with tiles numbered from zero. The first
and last tiles stay backed and can still use the existing argument
reuse. Raw skip export stays at 1,199,112 ticks. At the 256 B/tick
move rate the protected result saves 178,944 ticks (6.27%). In
the QKV phase the new range and the output slots together reserve
1,966,080 B. The unchanged producer prefix still sets the overall
peak of 2,065,408 B, and the argument reservation stays at
2,064,384 B. The selected path uses six fills, six ordinary
backed loads and 30 local result loads, replacing 36 backed
loads. This removes 7,077,888 B from QKV DMA reads, while
charging 8,847,360 B of local operand reads and 1,769,472 B of
result writes. First and final outputs refer to the same exposed
cut as the backed calendar.

The serialized versions charge separately for the DMA read and result
write while conservatively holding both endpoints for the sum.
Reducing move service to 64 B/tick still saves 68,352 ticks (2.39%)
in the narrow-DMA profile. When DMA already serves 256 B/tick,
the added fill and local service fail to improve either deadline
in every tested tile set. This comparison shares a schedule model
with the coupled retained-input study. The [banked feeder](../2026-12-20-sana-qkv-feeder-banks/README.md)
uses a different architecture for operand preparation, so its
timings do not constitute a matched head-to-head comparison.
No device timing or new native-model numerical replay is included.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-post-fence-placement-20261220).

```sh
python3 scripts/check_sana_post_fence_placement.py --ports narrow --output /tmp/sana-narrow.json
python3 scripts/check_sana_post_fence_placement.py --ports wide --output /tmp/sana-wide.json
python3 scripts/check_sana_post_fence_placement.py --ports narrow --serial-fill --output /tmp/sana-serial256.json
python3 scripts/check_sana_post_fence_placement.py --ports narrow --bridge 64 --serial-fill --output /tmp/sana-serial64.json
```

The [coupled replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50669481888)
provides the [narrow](narrow.json.gz) and [wide](wide.json.gz) cases.
The [serialized replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50669624212)
provides the [256 B/tick](serial256.json.gz) and [64 B/tick](serial64.json.gz)
move cases. The results include all schedules, original controls,
footprints and archive digests.
