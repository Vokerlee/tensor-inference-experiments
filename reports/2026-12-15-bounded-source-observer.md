# Bounded BF16 source-error statistics: first independent finite gate

The first hosted gate passed for all 4,449 configuration/source rows and
88,980 queries. Exact rational values and independently enumerated FP8
codebooks verified every prefix, merge, decision and paid replay. Ninety
invalid API calls rejected atomically; eight deliberately damaged records
were detected. This establishes finite implementation evidence, not general
proof, priority, neural quality, target latency or energy savings.

## Contract and bounded state

The input is finite BF16. For a fixed precision `p`, the observer tracks count,
maximum magnitude, minimum nonzero binade, source squared norm `S`, and nearest
unbounded-exponent `p`-bit squared loss `R`. It retains no source payload.
`S` and `R` are integers in a common squared unit set by the smallest nonzero
source binade. Lowering that anchor by `d` requires shifting both counters
by `2*d`; shifting by only `d` is an explicitly rejected fault.

The declared source class limits count to `N` and nonzero binade span to `D`.
Before a violating update, the observer clears its numerical counters and
enters a sticky fallback state. Count saturates at `N+1`; range information
remains available. A maximum/minimum range failure cannot silently truncate
the counters. This is append-only behavior, not a sliding-window algorithm.

The implemented sufficient widths are
`WS = ceil(log2(N)) + 2*D + 16` and
`WR = max(1, ceil(log2(N)) + 2*D + 15 - 2*p)`.
For `N=256`, the tested `p=4,D=13` class uses 50/41-bit counters, and
`p=3,D=28` uses 80/73-bit counters. The model checks these widths even though
Python itself has arbitrary-size integers. Work ledgers are instrumentation
and are excluded from bounded semantic state; they are not free hardware.

A query supplies a covering power-of-two scale `2^a` and source error budget
`E <= S*2^-k`; `k=None` denotes zero permissible error. E4M3FN requires `p=4`,
E5M2 requires `p=3`. The prototype restricts `a` to `[-160,160]` and `k` to
`[0,32]`. Arbitrary FP32 scales, clipping and flush-to-zero are outside this
contract.

If the minimum nonzero source binade satisfies `emin >= a+g+p-1`, where `2^g`
is the format's unscaled subnormal quantum, the finite-codebook error equals
`R` exactly. Otherwise the observer uses
`R <= E <= min(S, R+n*2^(2*(a+g)-2))` and may request refinement. Range
noncoverage is distinct from a class fallback and is checked first.

## Frozen corpus and independent checks

The corpus contains all 1,365 sources of lengths zero through five over
`{0,1,17/16,2^-14}` plus 59 named recipes and all their reversals. Each source
is evaluated under three configurations: `(p,D,N,bits)` equal to
`(4,13,256,64)`, `(3,28,256,128)` and `(4,0,2,32)`.

Named cases cover the earlier boundary, zero padding, descending and ascending
binades, maximum-significand boundary cases, signed BF16 extremes, and counts
at and beyond the declared limit. Every prefix, including empty input, is
retained. Midpoint, reversed-half and empty-child merges include complete
states and separate source/merge work. A merge's work need not equal a direct
scan's work: its children can do work before their combined source violates
a class constraint.

Four scales, from one below least coverage through two above it, are queried
at shifts `{None,0,10,12,32}`. Complete casts, exact errors, rational baseline
decisions and actually replayed providers are preserved. Every refinement
and covered class fallback pays a fresh logical source pass and codebook
casts. This ledger is distinct from the evidence oracle's own casts.

| Recorded result | Count |
| --- | ---: |
| Accept / refuse | 13,260 / 15,972 |
| Refine / class fallback / uncovered | 48 / 37,545 / 22,155 |
| Queries certified by exact normal-range error | 28,700 |
| Rational baseline refinements | 5,082 |
| Baseline refinements resolved by the new observer | 1,804 |
| Evidence casts | 85,887 |
| Paid replay reads / casts | 246,150 / 246,150 |

These are frozen stress-corpus counts, not neural-network frequencies. The
48 refinements cannot be compared in isolation with the baseline's 5,082:
the new observer also pays for 37,545 class fallbacks. In particular, the
earlier 14-value BF16 boundary exceeds the E4 class's span; its error is
resolved by the paid exact provider, not the compact counters. Thus a small
counter width alone does not establish a useful admission policy.

The `15/8` plus `(9/8)*2^-13` fixture remains inside that E4 span. At a coarser
covering scale, intrinsic error is zero but actual error is positive. Claiming
normality there would falsely admit a zero-error query; the independent
audit rejects that change. Other corruptions target anchor, double
realignment, energy, intrinsic error, both fallback types and merge work.

## Reproducibility and limits

The source was frozen before the first hosted push at
`ff89d381c182df6c0ee4b37634a674f045c3fe9b`, tagged
`research/bounded-source-observer-source-20261215`. All six transitive source
files are bound in the manifest, including two unchanged prior dependencies.
Protocol SHA-256:
`44d5a69cde1bf1d70f03187e6e3c54f614af4cbfbf66616d274134a5f4632aba`.

[Hosted run 49392297173](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49392297173)
passed on attempt one. Producer/auditor CPU user times were 3.18/3.65 seconds,
wall times 3.59/3.67 seconds and peak RSS 21,596/36,260 KiB. They perform
different verification tasks; these times are not target performance or a
speedup comparison. The gate used pinned Python 3.12.16 and the standard
library, bounded CPU/wall/memory and a standard hosted CPU runner. No models,
packages, caches or artifact uploads were used; no local numerical execution
was performed.

[The evidence directory](statistics/2026-12-15-bounded-source-observer)
contains the full hosted log, manifest and complete six-member ZIP. Its
617,608-byte capsule preserves 17,543,454 uncompressed bytes, including every
prefix and query, all invalid calls and all eight corrupted records. ZIP
SHA-256: `c5f7884211bea7fb16816bdbe7c6ba583a5e9c3a595708bdd48da4e68af39009`.

An operational comparison still needs matched known-scale direct scans,
max-only admission where a loose budget permits it, and retained raw-source
controls. Operand lifetime, encoding, observers, realignment, memory conflicts
and recovery must be paid. A source error certificate does not by itself
bound a receiving GEMM or network output. No simulator integration, target
energy claim or universal adaptive-precision advantage follows from this gate.
