# Source preparation weakens the joint precision payback

Matched packet and receiver checks do not establish an energy win for the
current joint precision policy. A stricter local budget loses in the declared
receiver-only service contract, while materialized fine8 staging adds substantial
local traffic. This makes source placement/reuse the next discriminating gate,
rather than another small optimization of the mode-search controller.

## Matched representation and numerical evidence

All studies reuse the earlier100-input joint trajectories; no network inference,
calibration, training or download occurred. Both prices have their own actual
native packet witness and independent audit. The wire allocator, price, budget,
basis and exact model parent must match before receiver profiling. Independent
native checks cover49 packets/602112 coefficients per price; nonzero FP32 bits
match and zero signs can differ. This is a separate native source, not packed
replay of every hidden activation in the model.

Each local grouped integer product/inverse witness has100352 checked values;
folded and explicit inverse outputs match byte for byte. Receiver-only counts
cover all100 inputs, while schedules use predeclared input0 and sequential N128
panels. Other input indices/physical contracts are not inferred from that sample.

## Receiver-only service is already a narrow tradeoff

The table sums18 layers and real N128 panels for input0. Contract: product
latency128, inverse latency1, two block buffers, independent issue/read/write
resources and prepared operands. Positive reduction favors the candidate.
These are abstract service units, NOT measured or predicted hardware cycles.
Fixed direct5/6 uses the same dense INT8 receiver issue path; its source formats
differ. The dense reference is127980 service units under this declared contract.

|Case|Row price|One inverse lane|Two lanes|Four lanes|
|---|---:|---:|---:|---:|
|energy-t4|0|-19.645%|-2.443%|+0.563%|
|energy-t6|0|-22.248%|-4.557%|-1.184%|
|identity-energy-t4|0|-0.776%|-0.776%|-0.776%|
|identity-energy-t6|0|-1.364%|-1.364%|-1.364%|
|energy-t4|1536|-14.080%|+1.597%|+3.261%|
|energy-t6|1536|-21.939%|-4.298%|-0.950%|
|identity-energy-t4|1536|+1.363%|+1.363%|+1.363%|
|identity-energy-t6|1536|-1.329%|-1.329%|-1.329%|

The stricter Haar t6 cases lose even with four inverse lanes, before charging
source preparation. The aggressive price1536 t4 case gains3.261% with four lanes,
1.597% with two and loses14.080% with one. This does not rule out an energy
benefit under a different mapping, but it blocks an automatic latency claim.
All432 schedules were checked in memory; four retained witnesses were checked
again after serialization. Final outputs and dense-index state remain dense.

## A smaller stored source can cause more execution traffic

For call l, let H_l denote packed header/directory bytes, U_l coefficient/edge
strip bytes and P_l the N128 panel count. One write, one metadata cache load and
one payload read per panel cost C_l=2H_l+(P_l+1)U_l on the encoded argument edge.
A direct stream S_l costs(P_l+1)S_l. Smaller total stored source does not imply
smaller total C_l when layer savings have different reuse factors.

Price1536 Haar t6 stores634268224B versus direct6 at651590400B, but its encoded
write+cached-read total is2023091072B versus2023008000B:83072B more, before fine
staging. This is a deterministic contract reversal, not a population-statistics
effect. The direct5 reference is1690771200B on the same encoded edge.

The current materialized-fine8 contract also writes every valid interior fine
code before the all-K decision, then reads only retained rows for emission.
Dropped rows do not incur that read. Fine staging is charged once per source,
not per N panel. The following decimal MB values keep the two memory edges
separate; their byte energy may differ.

|Case|Row price|Fine staging MB|Encoded argument write+reads MB|Encoded saving versus direct5 MB|Encoded saving versus direct6 MB|
|---|---:|---:|---:|---:|---:|
|energy-t4|0|1380.071|1567.088|+123.684|+455.920|
|energy-t6|0|1468.187|1962.286|-271.514|+60.722|
|identity-energy-t4|0|1507.464|1861.595|-170.824|+161.413|
|identity-energy-t6|0|1510.989|2163.546|-472.775|-140.538|
|energy-t4|1536|1313.984|1673.142|+17.629|+349.866|
|energy-t6|1536|1448.269|2023.091|-332.320|-0.083|
|identity-energy-t4|1536|1458.556|2008.702|-317.931|+14.306|
|identity-energy-t6|1536|1510.293|2187.077|-496.306|-164.069|

For example, price1536 t4 saves17.629MB against direct5 on the encoded edge but
adds1313.984MB fine staging. Under hypothetical uniform per-byte costs, the fine
edge would need to cost less than0.01342 times the argument edge just for those
two terms to break even. Matrix/partial savings and all other costs are excluded:
this is neither a total-energy impossibility threshold nor an energy prediction.
A fused/online encoder may avoid materialization only with a different validated
schedule, not by deleting that term from the present contract.

## Source work and readiness remain consequential

Haar still requires1889280000 scalar additions and944640000 scalar half operations
across100 inputs, independent of price or tolerance here. The observer has
2267136000 valid three-field values versus2628403200 padded software values.
Virtual K zeros may be gated in hardware, but primitive counts do not identify
gates, clocks or energy. A cheap error-statistic implementation needs explicit
reduction, state, fanout and ports. K256 fields have exact22/16/12-bit bounds,
so a nine-byte statistic/exponent record is a possible tighter representation
than the26-byte prototype. It is not an implemented packed hardware record.

The chosen buffered Haar source contract peaks at395264B per packet; identity
at55168B. These are phase reservations for one explicit materialized arrangement,
not minimum storage, a verified live/bank allocation or target memory-fit proof.
Producer raster line buffers, the GRN global-statistics barrier, source gather,
argument cache accesses and decoder service remain separate. Earlier raw writes
are not assumed saved merely because encoding occurs after that read.

## Research decision and evidence

The current representation retains useful measured task/byte/matrix tradeoffs,
but its stronger t6 quality points do not yet justify a low-overhead deployment.
Further search should change source dataflow/lifetime or examine the broader
convolution/Winograd paths instead of assuming comparator savings settle the
problem. This result is an implementation gate, not a universal rejection of
spatial transforms or runtime quantization. Existing source decision quality
and kernel arithmetic must be retested if the dataflow changes the operator.

[The capsule](statistics/2026-12-04-spatial-joint-source-costs/README.md) retains
all eight public-source reports, arrays, logs and witnesses. Independent checks
recount14400 calls and separately recheck460 persisted packets/15178 inverse
operations.61 wire/receiver and seven source-obligation/audit cases pass.
The previous [joint quality comparison](2026-12-04-spatial-joint-modes.md) and
[decision-preserving controller replay](2026-12-04-spatial-joint-thresholds.md)
retain their distinct scopes. The existing hardware precedent
[ASC](https://arxiv.org/html/2312.08176v1) also retains complete candidate queues
and pays for parallel reduction/selection logic; arithmetic simplification alone
does not establish encoder throughput.
