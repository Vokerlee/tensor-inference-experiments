# Finite norm observations: acquisition remains a narrow, unverified opportunity

This saved-data control asks whether the early-norm opportunity survives a finite number of paid sign projections. It uses the eight complete-output cohorts from the [previous control](2026-12-11-full-output-opportunity.md): two ConvNeXt V2 M128/K768/N192 cases and six SANA M16/K2880/N1152 cases. No new weights, activations, candidate rounding draws or neural-network executions are needed for this screen.

[Hosted run 48809695641](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48809695641) passed 12 tests and independently replayed 5,266,944 admission ceilings and 762 calibration constants. Immutable source `b3905756402ae0f8cb25ecff1699b775d29c7064` is pinned by `snapshot/norm-probe-ceiling-2026-12-11`. The full count range 1 through 127, both calibrations, all 72 source configurations, four relative budgets and three input widths are retained.

## Interpretation of the bounds

Let Y be the fixed reference output and Z the random candidate output of the complete operation. A source radius r, fixed before the source rounding draw, has the assumed contract P(||Z−Y||F > r) ≤ alpha. Independently of that draw and candidate, take s independent Rademacher sign vectors and form U = Z R^T. A probe calibration c gives P(||U||F² > c ||Z||F²) ≤ delta. Thus ||U||F/sqrt(c) is a probabilistic lower witness of the candidate norm; it is not an estimate of the candidate error itself. The early gate admits only if r ≤ epsilon ||U||F/((1+epsilon)sqrt(c)). Source alpha and probe delta are separate; the served-error bound is alpha+delta under these contracts.

The centered Gaussian comparison in [Hsu–Kakade–Zhang, Remark 2.3](https://www.cs.columbia.edu/~djhsu/papers/quadratic-ecp.pdf) gives a quadratic MGF bound for sign inputs; the hardware coefficients do not become Gaussian. After normalizing by ||Z||F², the MGF is bounded by (1−2 theta)^(-s/2). We compare the convenient closed calibration c = s + 2 sqrt(s log(1/delta)) + 2 log(1/delta) with the stronger Chernoff calibration solving (c−s−s log(c/s))/2 = log(1/delta). These are FP64 research constants, not outward-certified native tables.

On the source-good event, ||Z||F ≤ ||Y||F+r. Admission therefore requires normalized probe energy at least q = c (1+epsilon)² r²/[epsilon² (||Y||F+r)²]. Its conditional probability is at most beta = min(1, s/q, exp(−(q−s−s log(q/s))/2)), with the exponential term used only for q>s. Consequently admission is at most alpha+(1−alpha)beta. When r>epsilon ||Y||F, admission also requires source or probe failure, giving the additional ceiling alpha+delta. Zero radius is handled separately. True reference norms appear only in this offline opportunity bound.

Substituting an admission **upper** bound into a service cost that decreases with admission gives a cost **lower** bound. A value below one leaves an opportunity; it does not demonstrate a saving. In particular, favorable ceilings must not be reported as observed acceptance rates.

## Coefficient slots and acquisition

The optimistic one-plane layout charges one output slot per sign probe without establishing coefficient fit. The bounded layout represents every possible integer sum of N signed W8 coefficients in balanced signed-byte radix planes. The proposed carrier allows digits −128 through 127. Two planes cover N192 and three cover N1152, so the first N128 panel permits at most 63 and 42 probes respectively while retaining at least one useful output. This is a conservative representation bound, not a measured required plane count. INT8 support remains a proposed hardware mode, rather than a property implied by existing FP8 support.

Every accepted operation pays ceil((N+B)/128) low-precision output panels with B actual coefficient slots. Rejection pays the first low panel and the complete paired reference. Actual K tails and paired-reference prices 1, 1.25 and 1.5 are included. Observation, weight preparation, source retention, digit recombination, memory and pipeline costs beyond this issue model are still unpaid.

We compare always acquiring a probe with selective acquisition that can choose the baseline. Selectors can choose one count for a family, separate counts per cohort, or count and input width per cohort. Those choices occur before the current bank. The optimistic selector uses offline reference information; no cheap implementable selector is claimed. A losing always-probe average cannot exclude selective acquisition.

## Results

The following lower costs use the optimized MGF calibration, bounded byte planes, source alpha=0.001, probe delta=0.001, A8 and paired-reference price one. Baseline issue demand is one. All additional budgets and controls remain in the capsule.

| Family | Receiver coefficient | Relative budget | Always-probe cost lower | Selective cost lower |
|---|---|---:|---:|---:|
| ConvNeXt V2 | Gershgorin | 5% | 1.249162 | 1.000000 |
| ConvNeXt V2 | Numerical spectral | 5% | 1.249028 | 1.000000 |
| SANA | Gershgorin | 5% | 1.057491 | 1.000000 |
| SANA | Numerical spectral | 2% | 1.057493 | 1.000000 |
| SANA | Numerical spectral | 5% | 1.005101 | 0.957954 |

For the last row, count selection per cohort and extra input-width choice give the same displayed lower bound as selective acquisition with one fixed count. Increasing the paired-reference price to 1.25 or 1.5 raises that selective bound to 0.972591 or 0.987228. The losing always-probe bound at price one therefore does not close the adaptive route, but its remaining whole-family opportunity is small before the unpaid costs.

At source alpha=0.001 and a 5% budget, the numerical spectral coefficient leaves just one of six SANA cohorts below the baseline in the strict encoded primary example: case05, block0 at the second captured step. It uses 42 probes/126 coefficient slots, with admission upper bound 0.648703 and service cost lower bound 0.747722. The other five encoded primary examples have cost lower bounds above one. The two ConvNeXt primary examples also lose. These conclusions concern this precise observer, source radius and captures, not all dynamic quantization.

Loosening probe risk changes the contract as well as the bound. For SANA/5%/encoded layout at price one, probe delta 0.05, 0.01 and 0.001 give always-probe lower costs 0.962984, 0.979332 and 1.005101; selective lower costs are 0.924655, 0.935948 and 0.957954. With source alpha=0.001 the respective total risk bounds are 0.051, 0.011 and 0.002. They cannot be described as the same fidelity setting.

The optimistic one-plane layout at the strict setting has always-probe/selective lower costs 0.975592/0.929952. Its apparent extra window depends on an unestablished coefficient representation and is not an implementable result.

## Next discriminating experiment

The surviving case warrants actual independent sign-bank sampling on existing captured inputs and matched complete W8, including ordinary cases as negative controls. First measure conditional admission for fixed, explicitly identified candidate outputs; then distinguish source-rounding variation from probe-bank variation. Compare confidence bounds on admission against the paid break-even threshold. Do not select a bank or candidate width after observing the current bank and apply a fixed-input guarantee unchanged.

This screen does not sample the probe law, certify finite spectral metadata, implement a native rounding generator, establish final network quality or estimate hardware energy. A valid finite probe that subtracts an error allowance cannot accept more than the ideal exact-U gate studied here. Further observer implementation is justified only if actual admission survives its issue cost. Otherwise preserve the negative result and change the observation or error contract rather than polishing this bound indefinitely.

Producer/auditor peak RSS were 338,176/328,920 KiB and wall times 0.95/2.25 seconds on the hosted runner; these are reproduction resources, never target-device timings. No local numerical execution, model download, cache or artifact upload occurred. [Complete evidence](statistics/2026-12-11-norm-probe-ceiling/README.md) includes every ceiling, all acquisition controls and the exact reconstructible run log.
