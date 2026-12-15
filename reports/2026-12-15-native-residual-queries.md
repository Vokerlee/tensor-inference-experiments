# Source-free native residual query programs

The first frozen hosted run passed the independent exact-source audit. Retained
canonical FP8 bytes suffice to evaluate the declared min/max, absolute value,
ReLU and power-of-two absolute-residual programs without the original BF16
tensor. Every intermediate result remains in the same format and scale.
This verifies a finite source-free capability, not a practical energy gain,
a general-real proof, or a newly established scientific priority.

## Numerical contract

The existing canonical encoder selects, within a fixed positive absolute
tolerance, the value with highest dyadic priority. An admissible parent holds
those canonical values in E4M3FN or E5M2 with one common power-of-two scale.
It also carries the original tolerance and source/version binding. A generic
epsilon-close cast is insufficient. Payload/provenance validity remains a
trusted producer obligation.

The new consumer receives a smaller explicit parent object: native payload,
format, scale, tolerance, identity and epoch. It cannot access original values,
maximum, precision requirements or first-failure observations. Programs are
ordered DAGs with copied coordinates, including aliases; zero; min/max; absolute
value; ReLU; and absolute distance to a power-of-two grid. Query constants use
the parent frame. Mixed frames, sums, products and argmax are outside this API.

The output is the canonical value of the query on the original source, rather
than its unrounded value. Consequently a zero result answers whether the
original query magnitude is within the same tolerance. This statement concerns
the declared operator language; it is not an end-to-end network quality claim.

## Complete finite evidence

| Domain | Preserved and independently checked |
|---|---|
| Normalized source | All 16,384 positive odd significand/half-integer-budget pairs, each with ten power-of-two residual queries |
| Period compatibility | 276 period/budget combinations, full declared source grids and explicit invalid-period witnesses |
| Native representation | 45,054 raw-word/frame/period rows covering every finite E4M3FN and E5M2 word, including both zero signs |
| Source-free programs | Six retained parents, 19 nodes each, two BF16 fixtures and three binary lifts |
| Semantic controls | Four explicit noncommutation/representation/provenance examples |
| Independent damage controls | Changed result word, query period, source binding and byte ledger all rejected |

The period corpus contains 16,986 individual mismatches for incompatible
periods; these are expected negative results, not validation failures. The
compatible set tested at each tolerance consists of reciprocal integer
multiples of q and even integer multiples of q, where q is the power of two
strictly above the tolerance and at most twice it. This finite corpus does
not establish the universal characterization over real inputs.

The native residual body decodes a significand/exponent, then either returns
zero, keeps the magnitude, or uses a mask, complement and minimum. Nontrivial
body-bit maxima were four for E4M3FN and three for E5M2. Exponent handling,
validation, exact re-encoding, addressing and instruction service remain
separate paid operations. No additional matrix multiplication is performed.

For native rows, branch counts were:

| Format | Zero | Identity magnitude | Fold |
|---|---:|---:|---:|
| E4M3FN | 7,362 | 7,140 | 3,024 |
| E5M2 | 12,876 | 12,438 | 2,214 |

The auditor imports neither candidate nor producer. It finds canonical values
by independently enumerating eligible dyadic grids, decodes raw formats
independently, evaluates programs on original exact BF16 values, and checks
native codebook membership. It also checks the declared row domains and
frozen query programs, rather than accepting producer totals alone.

## Boundaries exposed by the controls

- Period 3, source 3/2 and tolerance 1/2 break the commuting identity.
- A signed nearest-grid residual changes sign after coarsening in the stated
  source example; the absolute-residual theorem does not cover it.
- Period 186 is semantically compatible at tolerance 1/2, but the residual
  of native E4M3FN value 256 is 70, which is not E4M3FN. Semantic compatibility
  alone therefore does not guarantee same-format execution.
- Ordinary decoded value 9/8 is within tolerance 3/32 of source 137/128,
  but gives a different zero predicate for the period-1 residual. Proximity
  alone does not establish canonical payload semantics.

Wrong tolerance, identity, epoch, nonfinite payload, future/negative references,
invalid coordinates and unsupported operations are explicitly refused.

## Cost comparison and practical limits

If the canonical FP8 operand is already needed, and no remaining consumer
needs raw BF16, omitting an additional original source removes 2n logical
payload bytes. That conditional lifetime statement excludes headers, encoder
work, other raw consumers, allocation and physical transactions. It is not
a measured storage optimum or energy saving.

The present reference validates every payload word on each query, then reads
four input nodes. Thus its logical validation-plus-coordinate reads are nine
bytes for the five-element fixture and eight for the four-element fixture.
Only three distinct coordinates are queried. A support-aware raw BF16 control
can read those coordinates in six payload bytes, before its own arithmetic
and metadata costs. The current fixtures therefore demonstrate no query-read
advantage for this validating reference. Reusing aliases or trusted prior
validation would require a separately priced interface and implementation.

When queries are known at production time, precomputed answers or compact
query statistics can be much smaller than a retained operand. For a simple
whole-group grid-admission predicate the earlier first-failure statistic is
already a strong control. General nonexpansive error bounds are also relevant:
the stronger canonical-output identity must justify any extra mechanism.
The current result supports studying unknown later queries and source
lifetimes; it does not establish that these particular query programs are a
useful neural-network bottleneck.

In particular, every primitive in this language is nonexpansive in the maximum
norm. Any input approximation within the tolerance therefore gives a query
answer within that tolerance. If its answer is exactly zero, that ordinary
bound already safely admits the original query. The canonical identity adds
completeness of the zero predicate, rather than inventing this one-sided safety
guarantee. In the ordinary-RNE control above, the discrepancy is a false
rejection: the original residual is within budget but the rounded residual is
nonzero. No unsafe acceptance is demonstrated by that control. A useful
application must establish the cost of avoided rejections against an existing
sound filter, including the canonical encoder and any required fallback.

## Reproduction and preservation

Frozen source commit: `ae8133570fe03e596247485f1c71a3e3f8c6fee0`.
Immutable tag: `research/native-residual-queries-source-20261215`.
[First hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49470662030),
job 152289888239, attempt 1, succeeded. No retry or local numerical run.
Python 3.12.16; standard library only; pinned checkout/setup actions; standard
Ubuntu CPU; no packages, models, GPU, cache, artifact service or paid runner.

Producer wall time 2.38 s, CPU 1.40+0.01 s, peak RSS 21,508 KiB; independent
audit wall time 3.39 s, CPU 3.33+0.01 s, peak RSS 27,732 KiB. These are hosted
verification resources and are unrelated to accelerator time or energy.

Complete rows, audit, manifest, log and source hashes are in
[statistics/2026-12-15-native-residual-queries](statistics/2026-12-15-native-residual-queries/index.json).
The seven-member ZIP is 280,771 bytes, containing 2,506,169 uncompressed bytes;
SHA256 `f8f2cc05d146cefea72e00aeb64cdabae7909a753ce6eaecfe83fd2f59f97369`.
The evidence preserves first-run records and the independent damage results.
