# Two retained source witnesses for a declared worst-fallback query

A candidate construction retains at most two values from each full native-word
interval, rather than enumerating every possible activation value. The frozen
finite gate independently checks 38,808 constructions and every one of their
796,142 source replacements. This supports a restricted representation result;
it establishes no device energy saving or completed general theory.

[Complete evidence and reproduction](statistics/2026-12-13-cofinal-quantizer-sources/README.md),
[successful run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49098166975).
Canonical source `8b52fb5825af4a208792bb1a2cee270605e1c0e9`; eight tests passed.

## Why a different representation is useful

The [resource-topology construction](2026-12-13-quantized-resource-topology.md)
showed that individually simple quantizers can have mutually incompatible
fallback events when their inputs reuse source values. Treating every local
maximum as simultaneously attainable can therefore overestimate a region's
worst score. A general finite-source analysis also faces a very large numerical
alphabet before it even considers the grouping structure.

This construction addresses that numerical alphabet for one declared query.
It preserves maxima of nondecreasing functions of fallback bits. It does not
preserve all possible fallback masks, minimum scores, arbitrary signed cost
comparisons, source distributions, actual decoded tensors or later feedback.
Two retained values per coordinate still permit exponentially many global
assignments; the previous graph optimisation difficulty is not removed.

## Supplied source and quantizer contract

Each source coordinate ranges independently over a full interval of values in
one common binary format, including gradual subnormals. Interval endpoints and
independence are supplied, paid information. Repeated gathers refer to the same
coordinate. Equal bounds do not establish independent copies.

The quantizer has one fixed odd positive code bound q, least covering dyadic
scale, nearest-even rounding and fixed common absolute error budget. Source
precision p must be at least bitlength(q)+1. Scale selection and decoded values
are ideal and unbounded: finite reconstruction, clipping, FTZ, NaNs, signed-zero
observations and arithmetic flags need a separate model. Integer codes in this
model do not establish native integer support on the target array.

## What the candidate retains and acquires

For each value, the covering exponent describes its contribution to the shared
scale. The first failing grid describes when its distance from a nested binary
grid first exceeds the fixed tolerance. A group fails exactly when its maximum
covering exponent reaches its minimum first-failing exponent.

A scalar-unsafe value can force every incident group to fail and is retained
alone for this worst monotone query. Otherwise the candidate uses a critical
grid determined by the common source quantum and tolerance. Below it, covers
cannot trigger failure. Above it, the construction relies on a scalar-safe
full native interval having one constant cover. At the critical grid it splits
low and high magnitudes. One minimum-first-failure witness per nonempty part
therefore gives one or two retained values.

Witness acquisition uses endpoint/native-midpoint peak queries and a binary
search over possible grid exponents; it does not enumerate native words.
The gate checks that every retained value belongs to the original interval.
For scalar-safe cases, every original value maps to a retained value with no
smaller effective cover and no larger first-failure exponent. Thus its previously
failing groups remain failing under the declared independent source relation.
The general argument remains a mathematical obligation beyond this finite check.

Acquisition counts are logical work, not cycles: supplied intervals, exact
arithmetic, source admission, retained metadata and query construction all have
costs. This is not a cheap observer for an unknown GEMM. Compared with the
existing exact scalar/box error envelope, the added capability concerns reuse
of source witnesses across overlapping scopes, not a better local error bound.

## Complete check and limits of its evidence

All 9,472 parent intervals and 187,840 admitted word occurrences are used,
including the existing BF16 and binary32 boundary fixtures. Per interval,
fixed deduplicated budgets are zero, max(0,s/4-Delta), s/4, s/2 and the old
literal worst scalar error; s is the coarsest covering step and Delta for zero.
No thresholds were fitted after observing results.

Of 38,808 reductions, 5,138 retain two values. The explicit BF16 interval
63.25–63.75 with q127 and budget 3/8 retains 63.5 and 63.75. Unsupported
precision p=bitlength(q) and sparse-source controls have at least three
incomparable effective signatures and are rejected. This does not prove a
lower bound against every conceivable task-specific two-state method.

The independent auditor checks all 7,242 point signatures, 2,865 distinct
native peak queries and all 162,473 ordered calls, including 80,688 binary-
search comparisons. Its literal native traversal is independent of the
candidate midpoint rule. Four deliberate corruptions are rejected.

The first run passed the producer but failed an auditor representation check:
zero-cover division made float tolerance strings. The sole v2 change uses an
exact rational constant in that audit. All five numerical input/output tables
are byte-identical across attempts; both complete logs/capsules are retained.

Hosted tests used 0.08 user CPU / 1.27 wall seconds, maximum RSS 17,456 KiB;
the producer used 21.76 / 22.19 seconds and 29,884 KiB; the auditor used
2.66 / 2.68 seconds and 59,560 KiB. These are verification resources only.
No local numerical run, model download, engine change or old evidence
replacement occurred.

The next substantive question is which source relations and overlap structures
actual tensor gathers admit, and whether a complete paid analysis path benefits
from this reduction. Correlated transformed coordinates, heterogeneous query
types, persistent controllers and whole-network quality require new arguments.
Generic dominance, constraint solving and floating-point verification remain
existing apparatus; the specific arithmetic law's priority is unresolved.
