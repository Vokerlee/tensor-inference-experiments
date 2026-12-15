# A finite rounding policy synthesized from a receiving-error certificate

This is a constructive reference implementation, with an explicit guarantee
and negative controls. It chooses each adjacent-rounding probability from the
current scalar's quantization-cell position and a prepared descriptor of the
receiving matrix. It needs no current-source correlation estimate or additional
receiving GEMM. The finite verification passed on frozen source
`dd2f84be109a4c6283eaaaa82112bd6398ac55bf`,
[run 49660667913](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49660667913),
job152958077349, attempt1.

## The implemented method

For decoded receiver `W`, a caller supplies sound constants
`H >= ||W||_2^2` and `g >= max_i ||W[:, i]||_2^2`, with `H >= g >= 0`.
They describe the actual decoded RHS and complete served operator, not merely
one physical output panel. A static RHS permits preparation without an accuracy
calibration dataset. Dynamic RHS descriptors require separate acquisition.

At one input, let `delta` be distance to its nearest code and `gap` the actual
containing adjacent-code spacing. If the probability of choosing the other
code is `a`, a sound contribution to the conditional receiving expected-SSE
certificate is `H*(delta-gap*a)^2 + g*gap^2*a*(1-a)`. Fresh pairwise-independent
rounding words are assumed, conditional on the fixed source and descriptor.

The policy minimizes this expression over every count `n=0,...,2^S`, where
the actual probability is `a=n/2^S`. Convexity reduces the search to two counts
around the continuous vertex; descriptor equality uses ordinary nearest
rounding. The implementation uses exact rational arithmetic as a reference.
It is not a fast native kernel or a new random generator.

The main conversion functions are in
[receiver_certified_rounding.py](../scripts/receiver_certified_rounding.py).
The independent auditor imports no candidate module: it finds the first
nonnegative discrete forward difference instead of using the vertex rule,
reconstructs native cells independently, and enumerates receiving outcomes.

## What the first test establishes

The frozen corpus contains19,800 scalar records, including360 guards. It
covers the declared BF16 range and sign mirrors, explicit boundary words,
two supplied scales, nine receiver ratios and random word widths4/16.
Exactly7,734 records have a certificate strictly below both endpoint
certificates. These are counts on an artificial prescribed corpus, not
neural frequencies, energy savings or accuracy improvements.

All scalar records and five receiving controls passed independent checks.
Receiver descriptors were checked using exact principal minors and column
norms. Eight semantic corruptions were rejected. The complete native BF16
alphabet, range-selection algorithm and accelerator/GPU instruction are
outside this verification. Random word width is not activation bit width.

| Receiving control | Actual RN SSE | Actual SR expected SSE | Candidate expected SSE | Candidate upper bound |
| --- | ---: | ---: | ---: | ---: |
| Aligned errors | 1 | 3/4 | 43/64 | 43/64 |
| Cancelling errors | 0 | 3/4 | 39/64 | 43/64 |
| Orthogonal receiver | 1/4 | 3/4 | 1/4 | 1/4 |
| Signed cancellation | 0 | 3/4 | 39/64 | 43/64 |
| Dense receiver | 137/256 | 425/256 | 249/256 | 105/64 |

In the aligned case, the same expected-SSE budget11/16 admits the candidate
certificate and rejects both endpoint certificates. This is an achieved
admission example under the declared local numerical contract.

The cancellation cases demonstrate why certificate dominance does not imply
smaller actual error on every input. In the aligned case, coordinated
deterministic rounding achieves SSE0 and beats the independent policy. The
dense case improves the certificate but still fails its configured budget1;
its actual candidate error is worse than RN. These are retained limitations,
not success cases removed from the comparison.

## Cost, prior work and remaining research

The local transformation has no block prepass. Current-budget admission still
needs accumulation of certificate contributions and source/fallback retention
until the decision. Descriptor delivery, count arithmetic, randomness,
conversion, buffering and control cost resources. No device energy, cycles,
neural task quality or network-level error composition was measured. The
native128/256 input widths do not set `H/g` and do not constrain whole `M`/`N`.

Biased stochastic rounding and bias–variance optimization are established;
see [Xia et al., 2020](https://arxiv.org/html/2006.00489v1), Sections4.1–4.2.
This implementation derives a particular objective from a receiving-error
majorant and minimizes its actual finite probabilities. It establishes no
scientific-priority claim over all biased/dithered rounding approaches.
Classical covariance identities and quadratic minimization are not inventions.

The useful outcome is an executable synthesis step and a precise separation
between guaranteed admission and realized error. A dissertation contribution
still needs a significant generalization and a useful implementation after
paying the observation/control costs. Simply changing scalar probabilities
is insufficient. Source-free worst-case envelopes and stronger coordinated
rounding remain essential comparisons.

## Evidence and reproduction

[Complete evidence](statistics/2026-12-16-receiver-certified-rounding/README.md)
contains the original197,432-byte four-member ZIP, the full324,775-byte log and
all seven source/input hashes. The protocol was frozen before code and source
identities before the first push. No numerical code ran locally; bounded hosted
CPU and Python3.12.16 standard library were used without models or packages.
Host verification resources are recorded in the index, not treated as device
performance. No unpacked duplicate is retained.

Use source tag `snapshot/receiver-certified-rounding-20261216` and its checked-in
workflow. Protocol SHA256:
`4867a67b903a2b1a00aaf878c6752b291ec32b2618d6c33ac3c859fb043d62d7`.
