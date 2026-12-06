# Exact integer columns: fewer source transformations, more retained traffic

Retaining a separable first-stage column halves source alignment uses and removes
one third of transform additions while preserving every saved receiving result.
It also introduces substantial INT16 storage and traffic. Under a simple logical
byte inventory, source plus intermediate traffic doubles. The component is a
measured resource tradeoff, not an established energy improvement.

## Executed schedule and arithmetic

The existing [zero-aware producer](2026-12-06-producer-zero-headers.md) reconciles
source cells onto one common power-of-two grid per window/K group. For one
transform column, the new provider computes four horizontal rows and retains
`4*M*K` INT16 values, where M is spatial windows and K is live input channels
(up to256). The four vertical coordinates then consume this column in order,
each serving all M rows under one prepared weight context. Only one column is
retained; the cache is overwritten before the next column.

Integer arithmetic is bounded exactly as before. Shared OR/CTZ normalization and
balanced signed radix256 digits feed the same actual INT8/INT32 products,
row-paired FP32 reconstruction, scales and six-plane inverse. Partially consumed
iterators invalidate the provider. No extra receiving matmul selects a format.
Column fingerprints and range reductions are offline validation instrumentation.

All48 saved SANA operators pass:4320 integer/scaled leaves and4,521,984 finalFP32
words are identical to the zero-aware stream, with350,313 actual products.
This preserves that quantized arithmetic contract; it does not prove equality
with the original network or introduce new complete-generation quality evidence.

## Paid work and state

| Quantity across all48 cases | Stream | Retained columns |
|---|---:|---:|
|Source alignment value uses|262,144,000|131,072,000|
|Integer transform additions|196,608,000|131,072,000|
|Common-header metadata examinations|524,288|524,288|
|Common-header code examinations|0|0|
|Actual receiving products|350,313|350,313|
|New retained-column I16 writes|0|65,536,000|
|New retained-column I16 reads|0|131,072,000|

The column cache reserves `8*M*K` bytes:128 KiB at M64/K256. Row scratch falls
from `4*K` to `2*K` bytes; two digit rows still cost `2*K` bytes. Common headers,
return metadata/masks, padded256-byte LHS, fixed512-byte retired vector, pair
register, weights and six result planes remain. These numerical buffer sizes
do not establish physical packing, bank service or complete shared-ARG fit.

Counting each source-code use as one byte gives262,144,000 logical source bytes
for streaming. Columns use131,072,000 source bytes plus131,072,000 intermediate
write bytes and262,144,000 intermediate read bytes:524,288,000 bytes in total.
Metadata, other state and actual physical transactions are outside this simple
inventory. Different memory levels or register forwarding can change prices,
but source reuse alone must not be reported as a total traffic/energy saving.
Smaller cohorts or displaced weights could add further costs.

## Range diagnostics, without crediting an unimplemented format

The independent audit also records a conservative first-stage width inferred
from source exponent metadata. Over recorded window/K/panel visits, widths9,
10,11,12,13 and14 occur709,4432,7118,3837,1132 and52 times respectively.
A hypothetical bounded representation plus a three-bit width code would total
about69.44% of fixed-I16 payload over these group visits. This is a sum over
visits, not simultaneously resident memory or an executed codec.

The actual implementation still stores INT16. Variable packing requires a
writer, decoder, addresses, metadata delivery and service proof. For example,
a K256 row at nine bits is288 bytes and can still require two256-byte aligned
bursts, just like a512-byte I16 row. Payload reduction alone does not establish
bandwidth or energy reduction. The bound also preserves only the existing
rounded source contract, not original-network accuracy.

There are122 entirely zero column contexts among1080 prepared contexts. They
occur in the five nearest-upsample convolutions already described in the
[existing support study](2026-11-24-winograd.md). This is confirmation in the
producer representation, not a new sparsity mechanism. The existing
`winograd_support.py` comparator must remain part of the strong baseline;
shape alone does not distinguish these operators from ordinary convolutions.

## Independent evidence and comparison boundary

Separate source/common-grid and small-matrix transform oracles reconstruct all
65,536,000 first-stage values and their hashes. Receiving identities are checked
against the preceding actual replay rather than independently recomputed by the
auditor. Twenty-three combined tests include source/row equivalence, INT64 dot
checks, tails, zeros and iterator ownership. The
[1.06 MB capsule](statistics/2026-12-06-producer-column-stream/README.md) preserves
the pilot, full replay, independent audit, every command/log and summary script.

Separable retention and intermediate-width minimization are established in
[Andri2022](https://arxiv.org/html/2209.12982v1); live group activation scaling
is also part of [Pan2025](https://arxiv.org/html/2412.19867v2). Neither this cache
nor a proposed narrower intermediate is claimed novel by itself. The next valid
comparison must charge intermediate traffic and live buffers alongside source,
weights and known support in the same argument arena, while retaining the
streaming alternative when caching loses.
