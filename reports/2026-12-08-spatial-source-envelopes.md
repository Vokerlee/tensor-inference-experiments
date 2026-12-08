# Source format can hide joint precision savings

On the existing ConvNeXtV2 Tiny trajectories, fewer retained matrix rows do not
translate directly into less work for the whole data path. At a declared source
service of 256 bytes per opportunity, the strict Haar case's ideal demand sum
falls by only 0.48% with FP32 source data. The conditional reductions become
2.38% for BF16 source placement and 4.68% for already prepared mixed packets.
These compare ideal resource demands, not executable schedules or chip latency.

## Matched saved data and resource alternatives

The study reuses the price1536, 200-input
[joint campaign](2026-12-04-spatial-joint-modes.md): four Haar/identity t4/t6
trajectories, each containing 3,600 calls to eighteen output projections. Its
products were CPU INT8/INT32 with ordered FP32 rescaling and a folded inverse.
The source activations were FP32. No new task inference, calibration, weights,
hidden activations or numerical endpoints were computed.

Each call pays K256 and N128 tails, 256-byte matrix input vectors, 128-FP32
partial returns and dense final writes. INT8 here is a proposed arithmetic
contract, distinct from the existing FP8 mode. Partial/bias arithmetic uses
the earlier declared fused vector service. The inverse either shares that
resource or uses one, two or four dedicated lanes. Existing causal-last hints
alter search work only; saved modes and outputs remain unchanged.

The grid also compares source bandwidths 256/512/1024 bytes per abstract
opportunity. These are explicit alternatives, not an inferred memory bus. Raw
FP32/BF16 reads are shared across N panels; materialized mixed packets and
strong fixed5/6/7/8 K-major streams have their actual aligned byte extents.
Prepared-source service covers one preparation/source traversal. Repeated
matrix delivery is separately charged by the fixed vector interface; additional
SRAM rereads, encoder staging and preparation are outside this envelope.

For each resource, its total work is divided by its declared service, rounding
up per call. The largest demand gives that call's ideal envelope; the table
sums those maxima. It omits dependency and finite buffering. A ratio between
such lower work envelopes is **not a bound on actual speedup**: neither design
is shown to attain its envelope.

## Source placement changes which savings remain visible

The following rows use bandwidth256, four inverse lanes and free price-query
service. Positive percentages mean a smaller ideal demand sum. The dense
reference uses the same matrix/partial contract and source placement; packed
rows use the fixed6 stream. These are exploratory task samples, not equal-quality
population comparisons.

|Saved case|FP32 source|BF16 source alternative|Prepared packets|Correct / native agreement|Logit relative L2|
|---|---:|---:|---:|---:|---:|
|Haar t4|1.100%|10.113%|16.138%|171 / 187|0.20555|
|Haar t6|0.481%|2.376%|4.677%|175 / 197|0.07446|
|Identity t4|0.461%|3.611%|4.821%|171 / 190|0.24269|
|Identity t6|0.101%|0.188%|0.188%|175 / 193|0.11998|

Native gives173 correct of200. Fixed6 gives174 correct/193 agreement and
relative L2 0.12369; fixed7 gives172/198 and0.05710. Those old measured controls
remain essential. The BF16 column changes only the accounting placement:
it does not establish that these predictions survive a BF16 source conversion.
Likewise, the prepared column excludes encoding and cannot establish a full
pipeline win.

With FP32 and bandwidth256, stages0–2 have identical dense/candidate envelopes
for all four policies. Their source demand hides the removed matrix work.
For BF16, stage0 still ties. This depends on N reuse: for example K384/N96
needs six FP32 or three BF16 source-vector opportunities per row at this
bandwidth, versus two K256/N128 matrix issues. K3072/N768 instead needs48/24
source opportunities versus72 matrix issues. This is a declared placement
comparison, not a measured frontend bottleneck.

## Cheap complete queries are not a free observer

Haar t6 retains14,158,982 of15,052,800 matrix-vector issues and adds8,333,278
inverse vector additions. Its source preparation inventory includes
3,778,560,000 scalar transform additions and5,256,806,400 padded three-field
statistic values. Those work inventories are retained, but their hardware
throughput is not supplied by this envelope.

The same case has1,245,387 cold price queries versus734,366 with causal-last
hints. For all bandwidth256/four-inverse-lane rows shown above, adding one
**complete query** per opportunity leaves the ideal sums unchanged, with either
search. This does not price a query as one scalar comparator: its parallel
row selection/reduction, word widths, state and wiring need implementation.
Dependencies between queries in a packet are also absent from the maxima.
The result therefore parks further query-count polishing; it does not prove
the controller can be hidden in a real schedule.

The earlier [source-obligation study](2026-12-04-spatial-joint-source-costs.md)
already charges materialized fine8 staging and panel-weighted operand reads on
its distinct 100-input campaigns. Those costs are not deleted or transferred
to the current 200-input quality points. Its materialization, source barriers
and finite receiver results remain separate implementation constraints.

## Consequence for further work

This narrows the useful implementation question to source representation,
placement and lifetime. A prepared-source advantage must survive encoding,
current statistics, local staging and actual reuse. Retaining only a faster
price search cannot establish that. The present analysis neither rejects
energy savings when throughput ties nor establishes them: reducing work on
one edge and adding work on another requires separate physical prices.

The [complete evidence capsule](statistics/2026-12-08-spatial-source-envelopes/README.md)
retains all14,400 records/1,440 scenarios, four inherited task metrics, exact
parent/NPZ/source hashes, unfavorable inverse-sharing cases and the summary
prototype. An independent auditor reconstructs geometry, mode-dependent
inverse costs, all aligned packet extents, causal search counts and scenario
sums without importing the envelope planner or byte pricers. All29 focused
tests pass, including seven deliberately corrupted record/grid/aggregate cases.
Peak scientific memory was384,077,824 bytes with no high/max/OOM events; no
models were downloaded.
