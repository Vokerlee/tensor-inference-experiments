# Centered score encoding through a linear-attention quotient

The [head-packing experiment](../2026-12-20-sana-linear-heads/README.md)
used centering inside an accuracy bound. This comparison moves the
centering into the score representation itself. It tests a score-row
pivot chosen by its largest positive denominator, and a per-channel V
mean subtracted before the first score contraction. Value mean subtraction
is a known control in
[SageAttention2, Appendix A.3](https://arxiv.org/html/2411.10958v6#A1.SS3).

For a score numerator (A), denominator column (b), query (q)
and a retained output vector (c), the stored numerator is
(R=A-bc). The decoded value uses

[
 rac{qR}{qb+epsilon} + c,rac{qb}{qb+epsilon}.
]

The correction uses the mass of the represented query and denominator.
When the exact denominator is retained, the matching exact mass drives
that correction. Unconditionally adding (c) can be wrong near the
epsilon floor. A scalar control with (qb=epsilon/4) and (c=2)
returns 0.4 for zero centered numerator, versus 2 from unconditional
restoration. For the finite replay the two terms are evaluated explicitly
in FP32. That path need not round identically to the original quotient.

The numerical comparisons include BF16, direct FP8 with joint or
separate numerator and denominator scales, direct per-column FP8,
and the centered forms. FP8 uses power-of-two E4M3FN scales and also
casts the query. The original four constructed score families are
replayed on their earlier seeds and on four fresh seeds per family.
The tolerance is the inherited maximum absolute quotient error of
`max(abs(V)) / 128` for each head and query. The pass rate for an
entire score instance also requires passing all 24 of its queries.
The proof check remains an exact-dot bound. A separate staged FP32
recurrence tests observed finite behavior.

An independent control uses the 48 stored post-softmax P/V rows in
the [attention certificate archive](../2026-12-20-attention-prefix-mass/README.md).
It compares direct and mean-centered E4M3FN V under both head-wide
and per-column scales and always casts P. One division uses the
original captured probability mass and another uses the quantized
mass. The centering correction follows the mass used by the numerator.
This tests a known-mass positive mixture. It is not a SANA linear
attention capture or a replay of the SageAttention2 kernel.

## Numerical results

These are FP32 recurrence pass counts out of 96 queries on the held
seeds. Direct per-column FP8 and direct separate head scales give the
same counts as joint direct FP8 in these cases.

| Held family | BF16 | Direct FP8 | Score pivot, separate FP8 scales | V mean before score construction | Score pivot with original denominator |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth | 96 | 15 | 96 | 96 | 96 |
| Balanced signs | 96 | 96 | 96 | 96 | 96 |
| Outlier | 96 | 96 | 96 | 96 | 96 |
| Small denominator | 96 | 2 | 48 | 48 | 48 |

In the smooth family the centered route passes all four complete head
instances, versus zero for direct FP8. All 96 also pass the exact-dot
certificate with full block statistics. In the small-denominator
family no complete head instance passes. In the held balanced-sign
family every decoded row passes and the tested bound certifies zero.
Score-pivot centering and mean subtraction before the first product
produce the same pass counts in this test and their intermediate
representations can differ.

In the captured P/V control, direct head-wide FP8 passes 42 of 48
rows with the quantized mass divisor, versus 39 after V centering.
With the original mass divisor the counts are 41 and 38. Per-column
scales give the same pass counts. These results prevent transferring
the controlled smooth-case improvement to this independent
positive mixture.

## Carrying a cheap pre-GEMM decision

When the producer creates FP8 Q, it can send three two-byte words
per head and query: the lower BF16 cells for the original and coded
query masses, and an upper BF16 bound on their absolute difference
mass. The decoder takes the upper end of each mass cell as that
mass's upper bound. The receiver combines these with whole-head
centered score peaks and minima. It drops support-conditioned
denominator floors to avoid needing per-block query information.
The checker verifies containment and actual admitted outputs on the
same fixtures. This is a conservative summary of the declared
exact arithmetic, with an additional finite check.

| Held family | Direct scores certified via six-byte summary | Centered score pivot certified via six-byte summary |
| --- | ---: | ---: |
| Smooth | 0 / 96 | 72 / 96 |
| Balanced signs | 0 / 96 | 0 / 96 |
| Outlier | 69 / 96 | 78 / 96 |
| Small denominator | 0 / 96 | 0 / 96 |

No certified query in this check violates the finite diagnostic
tolerance. The 72 smooth admissions leave a real fallback question
that the full-statistic 96/96 result conceals.

## Same-interface service

The [head calendar](../2026-12-20-sana-linear-heads/README.md) prices
the extra center and scale metadata, fragment packing, shared
vector restoration, and the original-versus-coded query needed
by the observer. The forwarded-summary variant reads the six-byte
record instead of rereading the wide query. It gives the producer
the reduction for free and grants fused restoration at the
quotient. These are optimistic receiving-cut costs without
fallback. Samples with uncertain accuracy do not count as a
realized speedup.

| Rates, B/tick (backing/result/RHS) | Best tested shared BF16 | Preformatted FP8 with explicit restoration | Preformatted FP8 with fused restoration only | Fused plus forwarded observer |
| --- | ---: | ---: | ---: | ---: |
| 32 / 128 / 256 | 109,840 | 114,571 | 100,019 | 116,414 |
| 256 / 256 / 256 | 68,008 | 99,767 | 79,287 | 88,791 |
| 256 / 1024 / 1024 | 59,473 | 91,648 | 71,168 | 86,282 |

At narrow backing, the best tested sequential mixed plan with
nine, eighteen, twenty-seven or thirty-six preapproved FP8 heads
takes 113,746 ticks. All have explicit restoration. They grant
the eligibility map before scheduling, with no switch overhead
between formats. Other interleavings can change this comparison;
their shared service floors remain in the evidence. In the two
wider cases the all-FP8 forwarded plan's vector workload alone
already exceeds the BF16 witness.

The numerical improvement therefore does not produce a tested
end-to-end win, even with no native fallback time charged to the
forwarded observer. The fused, preapproved route at narrow
backing keeps an opportunity if a concrete producer and consumer
can jointly realize that contract.

## Reproduction

```sh
python3 scripts/sana_centered_score_frontier.py --output /tmp/sana-centered-score.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50556542904)
and [complete results](result.json). The [initial check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50556368734)
covers the same representation and archive tests before the
six-byte-summary comparison.
