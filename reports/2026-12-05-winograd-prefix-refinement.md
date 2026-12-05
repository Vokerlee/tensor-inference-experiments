# Exact prefix queries work, but backing reads consume the cache benefit

The reference algorithm preserves all1728 declared F2/POT8 queries and optional
E7 states. However, scalar repair percentages greatly understate32/64-byte
backing traffic. Uniform use has almost no favorable64-byte aggregate margin
even before extra arithmetic. Some layers remain favorable under an optimistic
cost model, so retain the variant as a limited component rather than discard
its entire mechanism or select it as a standalone PhD contribution.

## Runtime contract and retained source

The existing eleven-bit max-relative BF16 rank format preserves larger values
exactly and marks small tails. A local prefix stores44 code bytes and a2-byte
maximum per32 values, optionally adding a2-byte tail maximum or4-byte signed
tail interval. Original BF16 backing is retained for uncertain queries and
other readers; no new raw copy or global-memory elimination is assumed.
All metadata comes from current source cells without activation calibration.

Two endpoint evaluations enclose an explicit finite FP32 F2 addition/subtraction
graph. This relies on monotonic rounded operations on representable endpoints,
not an assumed exact-real error radius. It certifies the current containing POT8
header and codes. Optional E7 preservation also certifies the rounded fractional
residual used by an observer; matching codes alone is insufficient for that
contract. Unknown query dependencies fetch their backing-line union and replay
once. No receiving matrix multiplication selects a result.

Adaptive filtered evaluation is established
[prior methodology](https://www.cs.cmu.edu/~quake/robust.html), including
[interval filters](https://www.sciencedirect.com/science/article/pii/S0166218X00002316).
Neither a new compression principle nor a new interval theorem is claimed.
An implementation must separately justify a useful source interface, cheap
guards, causal storage and complete costs. Arbitrary accelerator arithmetic,
subnormal quantizer scales and overflowing transforms are outside this prototype.

## Measurements and interpretation

Two already-used SANA inputs supply24 operators and16 sampled input windows
each. All48 transformed sources match saved native values numerically;30 are
byte-identical and18 differ in zero signs. Queries preserve the declared
integer/fractional results, not raw FP32 source bits or the older linear-scale
controller as a whole. No complete changed decoder or generation metric ran.

Per input, the unique sampled BF16 payload is9,547,648 bytes. Optimistic compact
cache sizes, without tags/mapping, are6,862,396/7,160,760/7,459,124 bytes for
header/tail-max/tail-interval modes. Original backing prefill reads are unchanged.
The following comparisons concern the extra backing reads, not total traffic.

|Bound mode, query|64B NHWC repair bytes, discovery|64B NHWC repair bytes, followup|Ideal backing/local energy-ratio break-even|
|---|---:|---:|---:|
|Header, q8|5,450,688|5,361,344|0.9853 /1.0017|
|Tail max, q8|5,108,160|5,013,120|0.9345 /0.9523|
|Tail interval, q8|4,839,552|4,748,288|0.8631 /0.8797|
|Header, q8+E7|5,547,456|5,466,944|0.9681 /0.9824|
|Tail max, q8+E7|5,539,264|5,458,240|0.8618 /0.8746|
|Tail interval, q8+E7|5,537,472|5,456,512|0.7543 /0.7655|

The break-even model prices one local write and one local read. Let S and P
be raw/compact unique-cache bytes, F the extra backing bytes, and let e_l be
the common local read/write energy per byte and e_b backing-read energy per
byte. Ignoring extra logic, profit requires e_b/e_l <2(S−P)/F. With nonnegative
extra encoding/guard/replay cost this condition is necessary, not sufficient.
Per-byte costs themselves require a physical model. Tags, alignment and bank
packing are omitted from P, making these margins optimistic.

For signed tail bounds and q8 alone, required scalar source values are393743/
392680: approximately8% of the sampled raw values. In NHWC,64-byte refinement
instead transfers approximately half the unique BF16 payload. NCHW64-byte
transfers exceed that payload because of layout and partly used lines. Scalar
reads would therefore give a misleading headline. All32-byte alternatives,
where some ideal margins are larger, remain in the evidence.

Endpoint/replay work is71,565,312 scalar additions per input versus15,654,912
for a strong shared-source raw F2 graph, before encoding, metadata, quantizer
and routing work. These are unlike operation counts, not measured energy.
The existing full lossless11 format also fails to transfer blindly from LTX:
it uses10,345,858/10,342,410 bytes against10,063,872 raw captured BF16 bytes.
SiLU-heavy source cells have many small tails and negative zeros. Exact raw
signed-zero retention has a different cost from preserving integer queries.

## Scope of the negative result and next combination

The header/q8 followup case has only a0.17% ideal ratio margin above equal
tier costs; do not describe every64-byte case as strictly losing. At the same
time, it offers essentially no allowance for the substantial unpriced logic.

Layer heterogeneity matters: an offline perfect RAW-or-best-prefix oracle at
64B NHWC/q8, equal tier costs and free logic admits12 of24 layers per input,
with1,236,832/1,336,480 byte-equivalents of net gain. This is diagnostic hindsight,
not a causal or calibration-free runtime admission policy. Strong full-lossless
RAW/prefix/zero alternatives and format-birth constraints remain comparators.

The broader useful interaction is that direct/im2col integer queries can use
the existing compact-source contract without the same transform refinement,
whereas Winograd and fractional observers need more information. Computation
path choice can change which source representation and lifetime are economical.
If the consumer and final transform scales are already known, early storage of
final transformed codes is another strong baseline. A future joint method must
beat these alternatives; this cache component alone has not done so.

The [complete evidence](statistics/2026-12-05-winograd-prefix-refinement/README.md)
preserves every prefix, required/fetched mask, code identity, layout case and
failure. Independent replay imports no producer codec, interval or mapping
implementation and reconstructs the point outputs from prefix plus fetched
views. It confirms all1728 query/read cases; universal interval correctness
remains a separate rounded-graph argument supported by primitive tests.
