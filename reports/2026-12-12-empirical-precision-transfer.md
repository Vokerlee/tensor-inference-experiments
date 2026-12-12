# Cheap current-input scores carry information, but training maxima do not certify transfer

At a **2% local relative-error budget**, the receiver-diagonal score selected
8-bit activation quantization for **25 of 256 held-out ConvNeXt rows**, with
no observed violations. The source-only score selected 17 rows. Randomly
assigning the same 25 eight-bit decisions would produce an expected
1975/128, approximately 15.43, violations. This establishes useful selection
information on the saved discovery corpus, not a sound guard or energy gain.

The limitation is visible in the same experiment: at 5%, both fitted scores
select 255 eight-bit ConvNeXt rows and one BF16 fallback, but **one selected
row violates the budget**. A maximum fitted on other operators is not a bound
for a previously unseen operator. No threshold was retuned after these results.

## Executed evidence and unchanged data

[Run 48930436762](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48930436762)
passed four tests, independent source-score reconstruction and exact saved-value
replay of all 64 policy readouts at
`8693347424927ec6a9ad9dd0d92fe1d9d97e8e31`. There were no failed attempts.
The source tag is `snapshot/empirical-precision-transfer-2026-12-12`.

The unchanged eight source groups contain 352 rows and three candidate widths,
4/6/8 bits: 1,056 row/bit cases. There are four receiving weight operators:
one ConvNeXt contraction with 256 retained rows, and three SANA contractions
with 32 retained rows each. Both invocations/denoising steps of each operator
stay together. This is only two model families and an already inspected
discovery corpus, not independent confirmation or a full-network benchmark.

No weights, new inference, random draws, receiving products or reference norms
were needed. Sources, fixed W8 identities, complete output domains, K256
quantizer and reference labels come from the three immutable parent capsules.
The targets reuse numerical squared RNE error and reference norms; they do not
certify served native arithmetic or exact-real/task-level accuracy.

## Available observation and policy

For current source x, fixed receiving W, column energies d_i=||Wcol_i||² and
the existing RNE candidate q_b, compare two scores:

    source:   sum_i (q_bi-x_i)² / sum_i x_i²
    diagonal: sum_i d_i(q_bi-x_i)² / sum_i d_i x_i².

The diagonal is reconstructed from saved exact integer column energies and
the SAME complete-domain W8 power-of-two exponents. All denominators in this
population are checked positive; there is no epsilon denominator. Computing
a score requires current scalar reductions and prepared metadata, not Wx or
an output-error label. These are baseline scoring ingredients, not claimed
new quantization formulas.

Each fold holds one whole receiving operator out. On the other three, fit
ONE multiplier shared across all candidate widths:

    alpha = max(1, max_training actual_squared_relative_error / score).

A zero score with positive training error fails closed. Also retain untrained
alpha=1 controls. At each of the parent's four budgets, choose the smallest
admitted width, or unchanged BF16 source if none passes. Candidate errors are
not assumed monotone in width. Calibration and decisions use exact rational
arithmetic on the saved numerical score values; no native policy implementation
or probabilistic calibration guarantee follows from that readout.

The fixed comparator is the smallest precision with zero TRAINING violations,
including BF16 fallback. Every fixed mode's test violations and a per-row
offline oracle are also retained. Matched-rate random assignment preserves
the policy's bit counts within the held-out operator. Its expected violations
are computed analytically; no favorable random seed is selected. Held-out
operators have a common source width, so this control also matches their
logical source payload.

## Results across the prespecified budgets

At 0.5% and 1%, both fitted scores choose BF16 for every held-out row. At 2%,
all SANA rows still fall back; the only eight-bit selections are the ConvNeXt
rows below. At 5%, the behavior changes as shown. None of the fitted policies
selects 4/6 bits in these readouts.

| Held-out operator and budget | Score | A8 / BF16 rows | Observed violations | Logical payload bits | Training-selected fixed precision / test violations |
|---|---|---:|---:|---:|---|
| ConvNeXt, 2% | source | 17 / 239 | 0 | 3,041,280 | BF16 / 0 |
| ConvNeXt, 2% | diagonal | 25 / 231 | 0 | 2,992,128 | BF16 / 0 |
| ConvNeXt, 5% | source | 255 / 1 | 1 | 1,579,008 | A8 / 2 |
| ConvNeXt, 5% | diagonal | 255 / 1 | 1 | 1,579,008 | A8 / 2 |
| SANA block 0, 5% | source | 29 / 3 | 0 | 806,400 | BF16 / 0 |
| SANA block 0, 5% | diagonal | 29 / 3 | 0 | 806,400 | BF16 / 0 |
| SANA block 14, 5% | source | 28 / 4 | 0 | 829,440 | BF16 / 0 |
| SANA block 14, 5% | diagonal | 28 / 4 | 0 | 829,440 | BF16 / 0 |
| SANA block 27, 5% | source | 14 / 18 | 0 | 1,152,000 | BF16 / 0 |
| SANA block 27, 5% | diagonal | 4 / 28 | 0 | 1,382,400 | BF16 / 0 |

The ConvNeXt BF16 payload is 3,145,728 bits. The diagonal policy's 2% selection
saves approximately 4.88% of that logical payload, before ANY observation,
packing, header or physical transport cost. The source-only selection's
matched-rate expected violation count is 1343/128, approximately 10.49.
The difference between 17 and 25 selections suggests value in receiver
information; it does not price obtaining that information.

The SANA 5% rows expose a weak fixed comparator: uniform A8 already has ZERO
violations on each held-out SANA operator. Every fitted policy above spends
more payload than that operator's A8 mode. Its training-selected BF16 comes
from failures on other operators. Thus improvement over that global fixed
choice alone is not evidence that input adaptation beats a strong appropriate
static mode. The untrained controls and all budgets remain in the capsule.

At ConvNeXt 5%, the fitted policy's matched-rate random expected violation count
is 255/128, whereas one violation is observed. Better selection is useful
evidence, but does not turn the remaining violation into a valid zero-risk
controller. A more permissive threshold can admit an unfavorable new input.

## Independent checks, cost and consequence

The auditor imports neither the new producer nor the policy core. It rebuilds
quantization through a different exponent search and explicit halfway/parity
rounding; scalar `math.fsum` reductions check all observations against the
producer's vector reductions at relative tolerance 2e-13. This tolerance is
for numerical observation replay, not an acceptance margin. Every decision,
multiplier and summary is then independently replayed exactly on the saved
values. Tests verify held-out labels cannot change training/actions, fail-closed
zero scores, nonmonotone modes, matched-rate counts and invalid domains.

The producer used 0.45s elapsed / 64,888KiB peak RSS; independent replay used
0.75s / 65,236KiB on the hosted CPU. These are reproducibility resources, not
chip measurements. No numerical work ran locally.

Keep this as a positive information-value diagnostic with a clear transfer
failure. Do not repair it by tuning this corpus's threshold, claiming all rows
independent, or replacing task quality by a uniform local norm requirement.
A useful next method needs justified conditional calibration or a different
observation/contract and a comparison with appropriate static controls.
Only four operators cannot establish generalization across networks. Native
observation arithmetic, source readiness/buffering, all candidate generation,
metadata reads and complete energy/dataflow costs remain unresolved. The
diagonal score's additional weighting is not automatically cheaper than its
extra eight safe decisions. No generic scoring or calibration novelty is claimed.

[Complete evidence](statistics/2026-12-12-empirical-precision-transfer/) retains
all observations, targets, operator/row identities, decisions, 64 policy
summaries, independent audit and reconstructible log. Capsule: 30,062 bytes,
SHA-256 `76c0dfce7680dfc171a995abe108150a315c92f0a9ed6722905a2126dbb05fc5`.
Report SHA-256:
`eb0e59eef8cdbb74f8c4a2211fb0b7ec0731c5a4513717c158b66b5ad8aa6d35`.
