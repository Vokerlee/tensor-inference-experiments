# Unary stream sharing: exact covariance and prefix semantics

This experiment asks whether marginal stream accuracy and pairwise-independent
random words suffice to justify a generic runtime precision controller. It
checks declared arithmetic models exactly; it does not reproduce an accelerator
or measure a neural network, device latency or energy.

## Numerical contract

There are K contraction lanes, T cycles and q possible threshold words.
Lane k has a fixed activation count c_k in {0, ..., T}, weight magnitude
p_k = w_k/q with w_k in {0, ..., q}, and product sign s_k in {-1, +1}.
The activation bit at cycle t is 1[t < c_k]. The decoded output is

    Y = (1/T) sum_t sum_k s_k 1[t < c_k] 1[U_(k,t) < w_k].

The reference is the exact dot product of these encoded operands,

    z = (1/T) sum_k s_k c_k p_k.

Source encoding error, scales, saturation and accumulator rounding are excluded.
All random words have uniform marginals. Four joint laws are compared:

- **Independent:** independent words for every active lane and cycle.
- **Common fresh:** one common word across lanes, freshly sampled each cycle.
- **Affine fresh:** U_(k,t) = a_t k + b_t in GF(q), including a_t = 0;
  independent uniform seeds are supplied each cycle.
- **Affine reused:** the same affine seed is retained for every cycle.

The finite-field affine family is classical; it is not proposed here as a new
generator. The tested fields are GF(4) and GF(16), with K = q and T = q.
The primitive polynomials and every operand are retained in the evidence.

## Exact laws and exhaustive results

For fresh independent or pairwise-independent lane words,

    E[Y] = z,
    Var(Y) = (1/T²) sum_k c_k p_k (1 - p_k).

Common fresh words instead give

    Var(Y) = (1/T²) sum_(i,j) s_i s_j min(c_i, c_j)
             [min(p_i, p_j) - p_i p_j].

Reusing an affine seed across time gives

    Var(Y) = (1/T²) sum_k c_k² p_k (1 - p_k).

These are deductions for the declared model, checked against complete finite
seed distributions. Temporal independence is required in the first two laws.
For GF(16), T = 16, all c_k = 16 and p_k = 1/2:

| Product signs | Independent | Affine fresh | Common fresh | Affine reused |
| --- | ---: | ---: | ---: | ---: |
| All positive | 0.25 | 0.25 | 4 | 4 |
| Eight positive, eight negative | 0.25 | 0.25 | 0 | 4 |

The table gives output variance. Activation norms and weight magnitudes are
identical across the two rows. A controller observing only those quantities
cannot infer the common-stream cancellation from them. Prepared receiver
metadata is not excluded by this observation; this is not an impossibility
claim for every calibration-free controller.

Pairwise independence also leaves a different tail law. For one cycle, all
K = q lanes active and p_k = 1/2, an affine map with nonzero slope permutes the
field, producing exactly q/2 ones. Zero slope produces either zero or q ones.
The endpoint probability is therefore 1/q, versus 2^(1-q) for fully independent
bits. At q = 16 these are 1/16 and 1/32768: equal variance, a 2048-fold difference
in this particular tail probability. An iid concentration bound cannot be
transferred merely because the variances agree. This is a textbook-family
counterexample, not a new general probability theorem.

## Deterministic control and stopping semantics

A balanced phase-accumulator weight stream, paired with the fixed thermometer
activation, gives

    Y_balanced = (1/T) sum_k s_k floor(c_k p_k + 1/2),
    |Y_balanced - z| <= K/(2T).

This is an established pulse-generation control. Its squared error is below
the independent random output variance in all eight constructed cases. That
does not establish typical neural-network behavior or hardware superiority.
Any proposed stochastic controller must retain such deterministic controls.

Finally, with a weight stream of ones, stopping a thermometer at t < T gives
min(c, t)/T under the original decoder: exactly activation clipping. Changing
the denominator gives min(c, t)/t, which is not generally a new encoding of c/T
at length t. Exhaustive half-up re-encoding checks find 1082 differences in
1420 cases with T in {4, 8, 16, 32}. No random-stream or accelerator-specific
assumption is needed for this witness.

## Interpretation and reproducibility

The test rejects a generic substitution of marginal error, iid tail laws or
prefix truncation for an actual joint arithmetic contract. It does not reject
stochastic computing or establish a novel useful optimization. In particular,
[PaYN](https://arxiv.org/html/2612.12358v1) uses a specified Sobol-based pairing;
these ideal random-word results are not measurements of it.

Relevant established foundations are
[stream convergence](https://jsm.ece.wisc.edu/docs/wu-aspdac2021.pdf),
[streaming accuracy and independence](https://jsm.ece.wisc.edu/docs/hsiao-aspdac2022.pdf),
[LFSR sharing](https://arxiv.org/pdf/2001.02077),
[affine pairwise independence](https://people.seas.harvard.edu/~salil/pseudorandomness/basic.pdf),
and [matched representation costs](https://csl.yale.edu/~rajit/ps/stochastic.pdf).
The variance and clipping calculations above are our direct deductions.

Complete enumeration covers 126 lane-pair joint tables, eight full output-law
cases, 1398 distribution bins and 1420 prefix cases. The independent auditor
uses carryless polynomial division instead of the producer's field recurrence,
dense coefficient products for full distributions and a cycle replay for the
balanced comparator. [Sources, statistics and audit instructions](statistics/2026-12-09-unary-sharing/README.md)
require only the Python standard library. No model or package was downloaded.

Entropy counts are not area or energy. A circuit comparison would still need
fresh seed delivery, field XOR networks, comparators, fanout, pipeline state,
accumulation, repacking and output movement at matched quality.
