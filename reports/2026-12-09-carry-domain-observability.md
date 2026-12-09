# When carry-active tests can observe intermediate normalization

## The bounded question

What normalized intermediate precision preserves every exact product subtotal
on the additional-carry input domain? This determines which normalization models
can be distinguished there. It extends the [paired final-addend test](2026-12-09-normalization-observability.md)
without identifying a unique physical accumulator implementation.

Generic format containment and elimination of exact roundings are established
by [Saiki et al., §§5–6](https://arxiv.org/html/2610.09005v2). The specific
normalization ambiguity is explicit in [Accurate Models, v4, §4.1.2 footnote3](https://arxiv.org/html/2512.07004v4).
The calculation below concerns a restricted finite source domain; those broader
methods and the general idea of arithmetic probing are not proposed inventions.

## Domain, bound and proof

Let each normal source have f fraction bits, with 1 <= f <= 10. Let K=2^m,
m>=1, be the number of products and S their exact sum. Normalize the maximum
raw product exponent sum and FP32 addend exponent to zero. Products have magnitude
less than four and the addend C has magnitude less than two. Consider the positive
carry-active predicate S+C>=4K; the negative case follows by changing all signs.
There are no exceptional values, flushing or exponent saturation in this model.

If any product were at most two, the remaining K-1 products and C could not
reach 4K. Thus every product is positive, exceeds two and has raw exponent sum
zero; C must also be positive. Write L=2^f, M=2L-1 and S=Q/L^2, where Q is
an integer sum of K products of source integers in [L,M]. Define

```text
Qmax = K*M^2
T    = (4*K-2)*L^2 + 1
W    = Qmax - T
```

The largest FP32 C is 2-2^-23. Since 2f<=20, an integer subtotal can meet the
predicate exactly when Q>=T. Any product below M^2 loses at least M integer
units. Consequently the least precision p* that represents every admissible
subtotal exactly is:

| Condition | Allowed subtotals | Sharp exact precision p* |
| --- | --- | ---: |
| W<0 | None | Not applicable |
| 0<=W<M | Only Qmax | 2f+2 |
| W>=M | A nontrivial source grid | 2f+m+2 |

In the last row, all sums lie in [2K,4K) on the L^-2 grid, establishing the
upper bound. Qmax-M is admissible and odd, so it attains the full bit length.
In the middle row, removing the power-of-two factor K from Qmax leaves the odd
integer M^2, requiring exactly 2f+2 bits. This proves sharpness rather than only
a sufficient conservative width.

For f>=2 and power-of-two K, the last row is K<=2^(f-2), the middle row is
K=2^(f-1), and K>=2^f is unreachable. The restriction K>=2 still applies.

| Source / K | Result on this carry-active domain |
| --- | --- |
| BF16, every nonempty power-of-two K | p*<=21; inserted FP32 subtotal rounding is exact |
| Any source with f<=8 | p*<=24; no inserted FP32 rounding discrepancy |
| FP16, K=8,16,32,64,128,256 | p*=25,26,27,28,29,30 |
| FP16, K=512 | Only maximal products; p*=22 |
| FP16, K>=1024 | Predicate unreachable |

The drop at K512 is real: the admissible source set collapses before becoming
empty. Increasing a fused group size does not monotonically improve observability.
These K values are modeled fused-dot sizes, not the dimensions of our NPU array.

## One pair excludes every insufficient precision

When p*>24, choose S=(Qmax-M)/L^2. Let H=2^(m-21) be the final FP32 spacing
above 4K. Choose the smallest H-grid point F>=max(S+1,4K+H) and set
C0=F-S, C1=C0-1/(2L^2). In all nine applicable domains both are FP32 values
in [1,2). Direct final truncation produces F and F-H.

For any intermediate precision 24<=p<p*, let h be its spacing and rho the
discarded subtotal residual. It satisfies L^-2<=rho<=h-L^-2 and h<=H/2.
Early rounding selects S-rho or S+h-rho. For either selection, the two subsequent
exact sums stay strictly within the same half of a final rounding cell.
Every fixed standard final rounding mode therefore returns equal values.
The same pair excludes all these precisions and all 16 fixed intermediate/final
IEEE rounding-mode combinations. A p*-bit intermediate retains every admissible
subtotal, so it remains indistinguishable by this particular rounding boundary.

Two scalar final-addend observations are minimal for the constructed subtotal
with unknown fixed modes: at p*-1 the two subtotal neighbors bracket S, and at
least one neighbor followed by truncation matches any individual carry-active
query. This does not cover modes that vary between queries, observations outside
the stated domain, or arbitrary other arithmetic differences.

Two observations do not require two PTX instructions. Alternating C0 and C1 across
output columns of one `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` gives
64 copies of each output in a single MMA on RTX4070. All128 words match exact
fragment reconstruction; all384 default-path control words preserve earlier
outputs. This validates only the K8 native case on SM89. The count concerns PTX
MMA invocations, not physical cycles or the number of lowered machine instructions.

## Evidence and implication

All120 declared domains, 432 precision/mode alternatives and 20 complete small
reachable-sum sets pass an independent audit. Small sets include both signs,
zeros and raw exponent sums -2,-1,0; the analytic argument covers all smaller
exponents. [Complete records and audit](statistics/2026-12-09-carry-domain-observability/README.md)
retain every case and full masks, including empty regimes and aliases.

This gives a concrete test-generation rule and a domain-specific stopping rule
for distinguishing models. It does not show that the full hardware models agree
outside this predicate, uniquely identify a physical carry bit, or produce a
faster simulator. Evaluating the predicate may itself require the subtotal;
a cheap runtime guard has not been established. No target-energy claim is made.
