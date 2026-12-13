# Prepared probability observations and native output reuse

**Result:** the frozen first test passed at
`0be01f9ecd12cdbe6300582a2b34673fa39edcc5`, tag
`research/prepared-probability-source-20261213`;
[run49123042532](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49123042532).
The observer certified all128 BF16 output words for three nonidentical queries
under the matched denominator. It certified none of those queries under the raw
denominator. This establishes finite output-fidelity checks, without establishing
a runtime, energy, hardware-conformance or general-framework result.

## Frozen source and observation question

The query is whether a previously computed operator output can be reused BEFORE
evaluating the next full QK/PV pair. Inputs are eight BF16 queries of dimension128,
256 BF16 keys and128 value features. Query0 is the anchor; query1 duplicates it.
Queries2/3/4/5 move1/8/32/128 coordinates one BF16 step toward positive infinity.
Queries6/7 double/negate the anchor. Every word is retained; no row was selected
after observing the result.

The deterministic dense fixture is
q0[h]=(-1)^h(32+(7h mod17))/512,
K[t,h]=((17t+13h+(th mod19)) mod65-32)/16, and
V[t,j]=RN_bf16(8+((11t+7j+(tj mod13)) mod17-8)/32).
Its positive value bias and small query perturbations are explicit assumptions,
not evidence of prevalence in trained networks. These formula-generated inputs
may also permit specializations beyond the retained reference implementations.

The declared two-pass arithmetic uses exact BF16 products, balanced FP32 QK
addition trees of depth7, scaling by the represented FP32 word0x3db504f3,
exact represented maxima, rounded FP32 subtraction and correctly rounded FP32
exp. Probability weights are encoded with the fixed nonnegative E4M3 codebook
0..256 divided by256, including zero and explicit RNE midpoint ownership.
Decoded values fit BF16. PV uses balanced FP32 trees of depth8, rounded division
and BF16 storage. Only the BF16 output is exported; no retained state is joined.

Two distinct operators share this numerator. The raw operator sums unquantized
FP32 exponential weights in its denominator; the matched operator sums decoded
weights. Matching changes the operator rather than merely instrumenting it.
Neither target is an online FlashAttention implementation or a measured chip.

Current key ranges/maxima and value extrema/grid statistics are paid inputs to
a conservative multiplicative envelope around the raw anchor weights. Source
normality, overflow and exp-domain guards are checked before using it. A prepared
profile answers the worst endpoint code-change sum within the envelope, retaining
open/closed rounding events and clipping. It abstains outside its region
1<=kappa<31/29. A32-bucket version rounds activation earlier and gives an upper
response. Native accumulation allowances and exact BF16 endpoint rounding then
test whether the whole output interval rounds to the stored anchor words.
The independent Cartesian response bounds coupled query results; attainability
of every Cartesian endpoint combination is not claimed for these queries.

## All outcomes

| Query / changed coordinates | Exact code-response bound | Bucket bound | Raw certificate, exact / bucket | Matched certificate, exact / bucket |
|---|---:|---:|---|---|
| 0 / anchor | 0 | 19/16 | yes / no | yes / yes |
| 1 / duplicate | 0 | 19/16 | yes / no | yes / yes |
| 2 / one | 1/8 | 19/16 | no / no | yes / yes |
| 3 / eight | 11/16 | 19/16 | no / no | yes / yes |
| 4 / thirty-two | 47/16 | 29/8 | no / no | yes / yes |
| 5 / all128 | 85/8 | 11 | no / no | no / no |
| 6 / doubled | source-domain refusal | — | fallback | fallback |
| 7 / negated | source-domain refusal | — | fallback | fallback |

Every accepted certificate agrees with the independently reconstructed native
output. Nonadmission means that this bound cannot decide; it does not prove that
the actual output changed. The identical-input comparison costs only128 query
word comparisons, and dominates the observer for queries0/1. Even the bucketed
raw bound can miss that trivial equality. Those rows are not useful admissions.
There were two source-domain refusals and no cap refusals in the matrix fixture;
the local suite separately checks the cap and out-of-region refusals.

For all six source-admitted rows, both physical K128 probability packets remain
provably active. This experiment therefore establishes no packet-skipping gain.
The full amplitude profile is unnecessary for that question: two packet maxima
require four endpoint-code lookups per query. Fixed ungated QK/PV panel counts
need no numerical observations at all.

## Strong exact reference and accounting

The static-anchor incremental reference caches QK/product/add/max trees, raw
and decoded weights, PV and denominator trees. It recomputes only dirty graph
nodes and stops propagation when a native word is unchanged. Changed maxima
invalidate all shifts, but unchanged shifts stop before exp. Unchanged codes
avoid PV work, and unchanged division results avoid BF16 recasts. Its full FP32
outputs match full native recomputation on all eight queries for both operators.

| Query | Cached common products | Cached common adds | Cached common word reads | Matched denominator adds / divides |
|---|---:|---:|---:|---:|
| 2 | 256 | 1,764 | 6,565 | 0 / 0 |
| 3 | 2,048 | 9,851 | 32,617 | 0 / 0 |
| 4 | 8,192 | 24,069 | 81,420 | 0 / 0 |
| 5 | 33,024 | 34,425 | 137,320 | 15 / 128 |

Full recomputation uses65,536 products,65,407 adds,255 maxima,256 scale
multiplications, subtractions, exps and codec evaluations each,128 divisions
and128 BF16 casts per query/operator. Cache comparisons, writes, control
comparisons, operand reads and copies are retained separately in every trace;
the table is not their total cost. In queries2/3/4 no decoded probability changed,
so the exact cache already avoids the whole PV stage. A useful observer would
still have to save enough QK work to pay its own acquisition and checking costs.

The conservative source-statistics ledger visits66,560 represented source entries
and allows1,064,960 scalar operations. This is once-per-source preparation rather
than a free service or a cost repeated eight times. The profile has256 events;
sort comparisons, codec lookups, coordinate preprocessing, prefix and bucket
work are retained. The bound/receiver query allowances are8,192 and12,288 scalar
operations per model, plus profile lookup. The exact profile uses8/9 comparisons
in the admitted rows; a bucket query uses one lookup. A direct scan shares the
same bound/receiver but performs512 endpoint codec lookups per admitted query.
On refusal, the policy must additionally pay its chosen full or incremental
fallback; the refused query is never counted as free work avoided.

These are conservative scalar and native graph ledgers with different operation
types. They do not establish which implementation is faster. Exact rational
verification arithmetic has variable bit cost and is not an implemented constant
cost hardware controller. The eight-query test establishes no amortized or
whole-path speedup over the stronger exact reference. Its534,516 cached bytes
retain both operators' native heaps/vectors/outputs; shared operands, addresses
and Python objects are excluded. A single-operator cache can omit the other
denominator/output state. Prepared memory is counted in scalars/event records,
without assuming a proven fixed-width representation for rational thresholds.

The BF16 matrix interface remains K128/N128 and T256 requires two K128 packets.
Encoded FP8 storage does not turn these MACs into FP8K256 arithmetic. Adding a
ones column to N128 would require a second N128 output panel; such an observer
would sum the actually consumed representation. No cycle or energy price follows
from these panel counts, and the cache belongs to reference software, not
automatically accelerator SRAM.

## Verification and interpretation

Eight unit contracts passed. The independent auditor replayed486 local cases,
3,066 profile queries,10,268 endpoint combinations,66,560 operand words,
262,144 QK and262,144 PV products, every native heap and all eight cache traces.
All2,048 exp inputs were checked with independent Decimal80/120-digit outward
brackets that round to the same FP32 word;1,747 inputs are distinct. Six corruption
categories were rejected. The auditor imports neither candidate nor producer.
The complete [evidence and source bindings](statistics/2026-12-13-prepared-probability/README.md)
include failures of certification, not just accepted examples.

The result supports studying the connection between the observation, the
quantized receiving operator and the exported output: the same conservative
source envelope has different certification power under the two normalizers.
It also demonstrates that a much cheaper, deliberately coarse response query
can retain the same three nonidentical admissions in this finite fixture.
Neither observation establishes a new general apparatus or unique algorithm;
endpoint quantization bounds, prefix queries, matched normalization and exact
incremental computation remain ordinary constituent techniques. Model quality,
prevalence, target arithmetic, acquisition amortization and a practically cheaper
observer implementation require separate evidence. Expanding this fixture's
row/grid count would not settle those questions.
