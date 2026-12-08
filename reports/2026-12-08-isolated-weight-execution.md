# Compatible isolated-weight scales: executed quality and packet controls

The [weight reconstruction screen](2026-12-08-isolated-weight-grid.md) now has
an executed compatible receiver. It improves average frozen-operator and
cropped-decoder fidelity while retaining the existing packed issue geometry.
It is a stronger standard weight-granularity control, not a new weight
quantization algorithm or an established hardware energy gain.

## Explicit scale contract

For one oriented inverse column let `P_i = q_i U_i` be its four integer
coordinate products, `i = 0, 1, 2, 3`. The fixed-isolation activation grid uses
one current scale for coordinate 1 and another for coordinates 0, 2 and 3.
The new prepared weight format likewise stores `beta_1` separately and shares
`beta_s` only across coordinates 0, 2 and 3. No activation calibration prepares
these weight scales.

The receiver scales the isolated product as `(P_1 * alpha_1) * beta_1`.
The remaining raw roles `P_0 + P_2` and `-P_2 - P_3` use the common activation
and weight scales at the previous FP32 retirement boundaries. The same packed
products and structural zero guard are reused. Independent source scales,
full sharing and other isolated indices are rejected by this initial format:
their raw-role fusion is not justified by these unequal prepared weight scales.

Default collectors still require all four weight scales to match. A distinct
prepared-format marker and collector validate the new contract; no fake equal
scales bypass the old guard. Explicit packing OFF supplies a matched numerical
reference with the same finer weight grid.

INT8 code payload is unchanged. Logical FP32 scales per output channel and
original K group grow from four to eight. Physical metadata compression,
residency and reads are not free: a fully populated N128 column can require
an additional 512-byte weight-scale vector per load cohort. Actual reloads
depend on scheduling and scale retention. Existing byte proxies below do not
include this additional metadata cost.

## Independent numerical tests and frozen operators

An independent wide-integer coordinate oracle applies explicit FP32 scaling
and spatial accumulation over every support mask, two K groups and zero weight
planes. Native CPU INT8 tests cover both orientations, C32/64/128/256/257,
output tails, empty weight panels, cache reuse and invalid scale/mode rejection.
The scoped regression passes 790 tests with two existing dependency warnings.

All 48 frozen operators from two existing inputs execute three declared
policies: the earlier coarse-weight packed control, new-weight unpacked, and
new-weight packed. Complete output uint32 words match between the latter two.
The old coarse output fingerprints, metrics, regional SSE and current source
grids replay historical results exactly after the API changes.

| Orientation | Coarse packed relative L2 | New weights, unpacked or packed |
|---|---:|---:|
| Row | 0.01898593 | 0.01798914 |
| Column | 0.01932027 | 0.01801854 |

Every measured frozen operator improves SSE in both orientations. Coarse and
new packed paths each issue 214,656 modeled vectors; new unpacked issues
221,824. The accuracy improvement is therefore measured at the same packet
count as coarse packing. It does not create another packet-count reduction.

## Complete current-input decoder

The complete 128px decoder uses the same existing central 4x4 latent crop and
24 selected dense 3x3 layers: 99.9014% of recorded dense-3x3 MACs, not total
model computation or energy. Other operations execute natively. Each campaign
repeats native inference twice and exactly replays the historical coarse
layer trajectories, work counters, final metrics and error tails.

| Orientation | Weight grid | Pixel PSNR vs native (dB) | Raw relative L2 | Maximum raw error |
|---|---|---:|---:|---:|
| Row | Coarse | 49.87390 | 0.00797734 | 0.06640625 |
| Row | Isolate-1 | 50.30473 | 0.00759616 | 0.087890625 |
| Column | Coarse | 49.28249 | 0.00855746 | 0.08203125 |
| Column | Isolate-1 | 49.87780 | 0.00798174 | 0.078125 |

Each new-weight packed/unpacked pair has identical final uint32 words, all
24 layer inputs/outputs and all 641 current source-grid records. Coarse and
new-weight networks receive their own propagated inputs; their trajectories
are not artificially frozen. Both grids use 892,928 unpacked or 794,496 packed
modeled returns.

The row campaign improves mean errors but worsens maximum raw error. Its
99th-percentile absolute raw error improves from 0.0234375 to 0.01953125.
Column maximum error improves and its 99th percentile is unchanged. Thus the
result is not universal error dominance. One cropped reconstruction does not
establish semantic quality, FID or performance over independent prompts.

## Hardware accounting and stronger controls

The independent [packed-header traffic auditor](2026-12-08-packed-inverse.md)
passes both new campaigns. The within-grid fixed-isolation tradeoff remains
unchanged: 11.02% fewer fixed returns, 7.07% more valid MAC slots, and a
12,513,280-byte reduction in the valid-operand-plus-return proxy at M64.
The proxy excludes the additional weight-scale metadata above. Materialized
packed inputs add 100,696,064 bytes; a proposed direct gather needs its own
port/routing cost. Prefix-state events, padding gating and vector pipeline
throughput can change the ranking. CPU duration is not chip latency.

Known finer scale granularity and prepared weights remain comparison controls.
BF16 F4, one-axis filtering, optimized loop orders and pre-memory inverse
aggregation are stronger algorithm/architecture comparisons. These results
support a useful compatible component, not a claim that it dominates them.

## Preserved evidence and reproduction

[Eleven lossless statistical payloads](statistics/2026-12-08-isolated-weight-execution)
retain both native frozen campaigns, both complete decoder campaigns/current
headers, traffic and historical-replay audits, and seven bounded job records.
There are no new models, captures or output-array archives.

`scripts/probe_isolated_weight_receiver.py --help` describes the frozen replay.
The existing complete-decoder driver accepts `isolated-weight-fixed1` followed
by `packed-isolated-weight-fixed1`; both use the same fixed-isolation source
policy. Its original default cases are unchanged. Restore archived report/header
paths before dependent commands, and retain the original local checkpoint/input
prerequisites. All recorded jobs complete under 3 GiB/no-swap/2-CPU limits
with the live host-space guard and zero OOM events.
