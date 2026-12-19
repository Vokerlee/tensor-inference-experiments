# Pack SANA linear-attention heads through the quotient receiver

The [native geometry replay](../2026-12-20-sana-native-receiver/README.md)
binds the checkpoint to 1,024 query rows and 36 heads of width 32.
In the [pinned processor](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/attention_processor.py#L5343-L5391),
each head's globally reduced score tensor supplies 32 numerator
coordinates and one denominator coordinate. The following product
therefore has K32 and N33 per head. The receiver divides each
numerator by its denominator with the declared epsilon.

## Static packing

This is dense block-diagonal scheduling on the same K128/N128 BF16
or K256/N128 FP8 interface. It does not partition the array internally.
Parallel head mapping already has hardware precedents, including
[Multi-Level Packing](https://openreview.net/pdf?id=ymfPxccNUZ) and
[PLENA](https://www.cl.cam.ac.uk/~tmj32/papers/docs/wu26-isca.pdf).

| Layout | Packets issued per query row | Denominator placement |
| --- | ---: | --- |
| BF16, one head per packet | 36 | Joint |
| BF16, three full heads per packet | 12 | Joint |
| BF16, split a head across neighboring packets | 11 | Retain its denominator across the split |
| FP8, contiguous packed columns | 10 | Retain its denominator across the split |
| BF16, four numerator heads per packet | 9 | Separate vector dot |

With BF16, at most four distinct heads can occupy the K slots. At
most three unsplit heads fit the N slots. Ten BF16 packets would
therefore require at least six split heads and at least 42 head
occurrences, above the 40 allowed by K. Eleven are attainable with
five pairs of packets, each pair covering seven heads, and one
packet for the last head. FP8 reaches the column lower bound
because the contiguous partition touches at most five K32 head
segments in any packet. A signed integer fixture checks all
1,188 useful dot products for every layout against individual
heads, with explicit zeros in the other K lanes.

The service replay counts duplicate logical query reads, full
256-byte LHS issues and 512-byte FP32 returns, block-diagonal
RHS construction and programming, stored split denominators
and final output writes. The shared vector server prices the
quotient, packing, and the optional exact denominator. The
dedicated-denominator case assumes an additional pipelined
dot resource. The three port rates in the table are backing,
result and RHS programming bandwidths in bytes per model tick.

| Layout | 32 / 128 / 256 | 256 / 256 / 256 | 256 / 1024 / 1024 |
| --- | ---: | ---: | ---: |
| BF16, one head | 249,037 | 147,626 | 101,785 |
| BF16, triples | 127,024 | 69,518 | 59,498 |
| BF16, split | 125,723 | 72,437 | 62,761 |
| FP8, format here | 161,324 | 103,935 | 102,386 |
| BF16, separate denominator on shared vector | 109,840 | 101,867 | 101,883 |
| BF16, separate denominator on dedicated resource | 107,792 | 61,483 | 53,984 |
| FP8, operands already formatted | 100,004 | 79,284 | 71,167 |
| FP8, already formatted plus optimistic observer | 109,558 | 88,790 | 86,281 |

At the two wider backing rates, splitting a head saves one issue
per row but loses to complete BF16 triples. The extra vector
work and repeated queries contribute to the difference. With
a single shared vector resource, putting the denominator on that
unit wins at narrow backing and loses at wider backing. The
FP8 format-here path alone needs 101,997 shared vector ticks,
even granting perfect overlap. At wide backing this excludes
a timing win over the feasible unmodified BF16 triple plan.

Preformatted cases grant the operand formats at the cut and
still pay for their packing and transport. Preformatted BF16
triple totals are 126,342, 68,008 and 59,473 ticks. At narrow
backing the conditional FP8 advantage over the best shared
BF16 layout shrinks from 9,836 to 282 ticks once an optimistic
observer pass is added. This excludes the cost of actual
admission, fallback and upstream format production. A scalar
FP32 vector baseline at 128 MACs per tick needs at least 304,128
dot-product ticks before division or transfers. That figure is
a floor for the declared vector path, with no comparison to a
dedicated FP32 matrix engine.

## Numerical action at the quotient

No native Q/score capture for this cut was found in the versioned
records examined. Each controlled family uses four independently
seeded score instances and 24 positive or sparse nonnegative
queries per instance. Keys are nonnegative and scores come from
actual products with the constructed V values. The accuracy
contract is maximum absolute quotient error at most
`max(abs(V)) / 128` per head and query. This measures a local
effect before the output projection. Both Q and scores are
encoded, with one power-of-two scale per head score matrix
and one scale per query head for E4M3FN. Separate denominator
tests keep the original Q and denominator column for that dot.

A pre-GEMM bound uses the absolute score and quantization-error
peaks and the query and residual masses. Positive score
denominator coordinates yield a lower bound from their
minimum and query mass. The centered variant forms a per-output
pivot from a positive denominator row and bounds the
residual of the numerator after removing pivot times
denominator. This uses the shared error and the same quotient
rather than changing the represented operator. Block-eight
bounds allow different score peaks and query masses for
four blocks within K32. Float32 dot and division diagnostics
are run separately from validation in the exact-dot model.

| Fixture | FP8 joint passes | FP8 joint certified, whole head | FP8 joint certified, centered | FP8 passes with original denominator |
| --- | ---: | ---: | ---: | ---: |
| Smooth | 40 / 96 | 0 | 0 | 26 / 96 |
| Balanced-sign values | 96 / 96 | 0 | 0 | 96 / 96 |
| Outlier values | 96 / 96 | 0 | 88 | 96 / 96 |
| Small denominator | 4 / 96 | 0 | 0 | 4 / 96 |

Block-eight uncentered summaries make the bounds tighter but
admit no additional queries here. With an original denominator,
the outlier fixture certifies 96 queries. Its smooth-fixture
pass count is lower than when both components are encoded
together. Joint encoding can preserve cancellation. The BF16
cases all meet the measured local contract. On the small
denominator fixture the BF16 bounds certify zero with joint
encoding and 48 queries when the original denominator is
available. No finite replay violates an admitted case in this
suite. The bound is derived for the exact-dot model, so this
empirical outcome is not a finite-precision guarantee.

This study identifies performance envelopes and an observer
that can distinguish some numerical outcomes. Its all-encoded
calendars cannot be treated as realized inference latency.
Packing groups, retained originals for failed admissions,
and extra early-format work still have to be evaluated together
on a native workload.

## Reproduction

```sh
python3 scripts/sana_linear_head_calendar.py --output /tmp/sana-linear-heads.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50555695793)
and [complete schedule and numerical counts](result.json).
