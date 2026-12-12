# Directed rounding preserves a restricted grouped bound; staging still matters

The fixed software-reference check confirms all512 prespecified upward
FP32 operations and three norm families against an independent Fraction
oracle. It also reproduces a case where individual norm bounds and actual
real dot products are finite, but combining norm metadata makes every
intermediate product overflow. Moving a small scale before those products
restores a finite safe bound. No accelerator speed or energy was measured.

[Complete evidence](statistics/2026-12-12-norm-summary-native/README.md),
[successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49004511838).
Source `a7b76e086357c9aa0aaadc7d851a39d4ea81b28e`; fourteen tests passed.

## Arithmetic and fixed coverage

Let U be rounding toward positive infinity into nonnegative FP32 values
with gradual underflow, including positive infinity. Define S2(z)=U(2z).
The fixed check tests U(2z) <= S2(U(z)) for exact sums and products of all
ordered pairs from sixteen edge words. It retains all256 additions and256
products, their exact values, rounded results and doubled comparisons.
Addition yields37 infinities and multiplication26. These results remain in
the corpus rather than being filtered out. No NaN or0*infinity is admitted.

The producer rounds integer dyadics in units2^-298 and prepares upward
square roots using integer roots and nested grids. The independent oracle
binary-searches ordered positive FP32 words with exact rational comparisons,
including exact square comparisons for nine prepared root fields. It imports
no producer rounder, grouping function or norm implementation.

For stored finite upper norm coordinates d_j,m_j,q_j and live upper
coefficients A,B,C, define

    F_j = min(U(A d_j), U(B m_j), U(C q_j)),
    T_hat = max_j F_j.

Factor-two shape bins are formed from the actual stored coordinates.
Replacing each occupied bin by its three maxima gives a grouped native
bound G_hat. Every fixed family satisfies

    T_hat <= G_hat <= S2(T_hat).

This is a finite check of the declared contract. The general derivation
still requires its proof. If S2(T_hat) is infinite, the upper comparison is
conservative and may be uninformative. The rounded stored-profile envelope
is different from the earlier real-norm T: arbitrary outward norm inflation
does not automatically preserve a dimension-only group-count bound.

## The compatible norm-overflow case

Put a=5*2^124 and x=(a,a,a,0). The receiving vectors are
w1=(1,1,1,1) and w2=(11/8,11/8,1/4,0). All source and receiving entries
are BF16-representable. Prepare exact A=a,B=3a and upward
C=U(sqrt(3a²)); receiving profiles are (4,1,2) and
(3,11/8,U(sqrt(123/32))). The square-root reference avoids naive FP32
squaring, which would itself overflow.

Both stored profiles occupy the same bin. Each individual rounded minimum
is3a, word0x7f700000; both actual real dot products are also3a. The grouped
profile (4,11/8,2) makes all three products overflow, so G_hat is infinity.
This does not invalidate the upper bound, but it prevents useful comparison.

With gamma=2^-16 and zero additive offset, late scaling leaves infinity.
First scaling the three source coefficients upward, then evaluating the same
prepared grouped profile, gives finite word0x778a9067. The independent oracle
checks this against the exact scaled receiving maximum and the factor-two
comparison. This is a different declared arithmetic staging, not an assumption
that arbitrary native program rewrites are bitwise equivalent.

| Fixed family | Groups | Unscaled per-output bound | Unscaled grouped bound | Late scaled grouped word | Early scaled grouped word |
|---|---:|---|---|---|---|
| Small original K64 collision | 2 | 4 | 4 | 0x38800000 | 0x38800000 |
| Small alternative K64 collision | 2 | 16 | 16 | 0x39800000 | 0x39800000 |
| Compatible K4 overflow | 1 | 0x7f700000 | infinity | infinity | 0x778a9067 |

Both small families have finite intermediate headroom and retain the scaled
factor-two comparison. The overflow family loses the unqualified late
comparison even though its final per-output scaled bound is finite. All
late bounds remain safe; infinity is not an underestimate.

Two scalar controls expose the same limits directly. At z=2^127,
U(gamma*S2(z)) is infinity, while S2(U(gamma*z)) is2^112. At eta=2^-149,
U(1.5eta)=2eta exceeds1.5U(eta). A nondyadic real approximation factor
cannot silently be reused after rounding.

## What this does not establish

These are exact software arithmetic references, not actual GPU/chip runs or
a contract for FTZ and unspecified custom accumulators. The fourteen tests
cover codec boundaries, roots, invalid metadata and corrupted product/group/
headroom records. Finite cases do not prove universal coverage or novelty.

Exact live norms and offline receiving norms have been supplied by reference
calculations; their runtime implementation and physical cost remain unpaid.
The exact dot products are offline verification work, not extra GEMMs in a
proposed live observer. Early scaling requires three coefficient operations
in this reference instead of one late scalar operation; those costs are
not free. Source availability, buffering, metadata service, backend error
and nonzero additive/bias terms still need a separate model. The fixed
postprocessing checks here use zero additive offset. This edge case does
not measure how frequently ordinary neural activations need such a path.
