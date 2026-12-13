# Exact local error envelopes from complete native source intervals

The implemented interval observer agrees with independent literal encoding on
every frozen scalar, pair and triple case. It computes a worst local source
quantization error without enumerating the source words in its candidate path.
The independent expected answers do enumerate or losslessly factor the complete
admitted products. This verifies a specific finite-source analysis primitive;
it does not establish a hardware optimization, simulator speedup or novelty.

[Complete evidence](statistics/2026-12-13-word-interval-envelopes/README.md),
[successful first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49087325805).
Canonical source `40139979d5777003b2e24fc39d0110266fa2c53a`, eight semantic tests.

## The numerical operation and supplied information

Each unknown source coordinate ranges over EVERY finite word in a supplied
closed interval of a binary format. Endpoints are admitted native values and
the joint source set is their Cartesian product. This is set factorization,
not an assumption of probabilistic independence. Gradual subnormals are included.
The API rejects a declared locked, sparse or unverified relation; it does not
infer an actual source relation from endpoint values.

For symmetric positive odd integer code boundq, the quantizer chooses the least
power-of-two step covering the current source maximum, then rounds nearest-even
to integer codes. The error is maximum absolute source reconstruction error.
The source precisionp must exceed the bit length ofq. Scales and reconstruction
are ideal mathematical quantities: quantized reconstruction can exceed the
source-format maximum. Scale caps, decoded-result overflow, NaNs, flags, FTZ
and signed-zero observability are outside this contract. Proposed integer codes
are not a claim about a native FP8 matrix instruction.

Valid intervals must be obtained separately. Inward trimming of real bounds is
part of source admission. It differs from rounding both endpoints nearest-even
or pretending every real number in a bound is an actual source word.

## The algorithm and why the source format matters

A range reduction finds the largest and second-largest coordinate magnitudes.
At the maximum possible covering level, an anchor coordinate can force that
level itself. With multiple independent anchors, a worst-error value can
coexist with another coordinate that forces the scale. With one anchor,
only that coordinate needs restriction to its words at the coarsest level.

For oddq and the stated precision margin, the first admitted value above the
covering threshold supplies enough error to dominate all its finer-level
scalar errors. A native successor handles the subnormal boundary. At steps no
larger than the source quantum, all source values are already exact; the next
step has exact finer levels. A fixed-grid interval maximum needs only an
admitted midpoint test and endpoint residuals. No candidate reference GEMM or
per-word search is used.

This gives a two-reduction O(n) mathematical observer with constant many range
fields apart from the supplied intervals. The Python prototype first normalizes
the input into a tuple, which costs O(n) storage and conversion work. Its
`interval_reads`, midpoint and residual counters describe the subsequent logical
algorithm, not complete Python accesses, allocated bytes, memory transactions
or hardware cycles. Source preparation, normalization, exact-rational operations
and eventual metadata service are additional costs.

## Complete finite results

| Domain | Cases | Admitted source occurrences |
| --- | ---: | ---: |
| Scalar intervals | 9,472 | 187,840 |
| Ordered pairs of intervals | 43,984 | 1,394,256 |
| Native triples | 24 | 424 |

Four toy formats cover all their scalar intervals. Two small alphabets cover
all ordered interval pairs. BF16 and binary32 use14fixed fixtures per format,
two code bounds, all fixture pairs and six triple templates. Those fixtures
include zero, signed subnormals, the normal boundary, largest finite words,
scale transitions and known points. Native-format coverage is this declared
finite fixture set, not every possible BF16 or binary32 interval.

The integer auditor independently encodes5,946unique point tuples. Indices bind
all repeated source occurrences without sampling. It checks every table error,
covering level, source-product binding, real-hull bound and logical-ledger limit.
Changing a finite bound, deleting an admitted source word, changing the declared
coupling and corrupting subnormal truth are all rejected. Five forbidden-import
flags are false: candidate, producer, old helpers, NumPy and Torch.

The exact finite bound is strictly below the real-hull result in5,258scalar
cases and11,991pairs. These are counts over constructed complete small domains
and fixed native fixtures, not a measured frequency in neural networks.
For BF16q127, interval63.25/63.5/63.75 has worst error0.25, while its real hull
has supremum0.5. Two independent copies permit0.5; locked copies stay at0.25.
Thus a real relaxation and an unjustified independent-copy assumption can
change the answer to a local precision gate.

The controls retain failure outside the premises: atp3/q5 the coarsest scalar
subset can miss a lower-level error; evenq2 has another such failure. A sparse
atom can lose the dominating intermediate word. The API rejects these declared
unsupported cases rather than silently extending the theorem.

## Cost, prior work and the remaining usefulness question

Tests used0.08user CPU/0.12wall seconds,17,196KiB maximum RSS; the producer used
10.36user CPU/10.39wall seconds,25,012KiB; the independent audit used3.60user CPU/
3.63wall seconds,67,004KiB. These are hosted verification resources only.
No local numerical run, model, checkpoint, dependency or engine change occurred.

For an actual known tensor, direct tentative quantization/error checking is
a strong cheaper control; this uncertainty observer is unnecessary. For an
unknown reference tensor, obtaining sound intervals may be the dominant cost.
The old [selective-reference slowdown](2026-11-24-selective-reference.md) stands.
The existing [source-only relational bound](2026-12-13-relational-rejoin.md)
is a candidate provider, not a demonstrated inexpensive deployed observer.
Its preparation, live products, endpoint service and rounding still need pricing.

[QEBVerif](https://arxiv.org/abs/2212.02781) already models discrete quantized
inputs, and [zonotopic quantization analysis](https://arxiv.org/html/2611.24648v1)
already provides correlation-sensitive abstractions and stated optimal relaxations.
[ZFP error analysis](https://arxiv.org/html/1805.00546v3) supplies a bit-level
compositional apparatus, while [BFP interval hardware](https://www.reliable-computing.org/reliable-computing-15-pp-069-080.pdf)
provides exponent detection, normalization and synchronized scale/rounding.
The existence of a numerical observer or hardware interval arithmetic is not new.
The comparison here concerns the specific adaptive-scale source/error contract;
an established priority or practical advantage is not asserted.

The immediate utility test must specify an uncertain-reference decision, a paid
interval provider and a complete competing path. A tighter local bound is not
final network accuracy, an exact global adaptive-plan cost or a speedup. The
[earlier finite-source planning gap](2026-12-13-finite-source-composition.md)
and all source-correlation restrictions remain intact.
