# Gate attribution: geometry rescues one case; the radius limits broader admission

The [previous conditional probe experiment](2026-12-11-norm-probe-sampling.md) rejected the strict encoded 42-probe setting despite small actual operator errors. This control distinguishes two causes: conservatism of the source radius and conservatism of a universal norm witness. It reuses the saved candidate outputs and random seeds, without weights, new inference or new source draws.

[Hosted run 48816765793](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48816765793) passed six tests and independently replayed 146,304 admission counts, 4,161,536 projection energy values and all 294,912 historical selected energies. Source `9d874d65f9ed6c39501a2d9778a8133ea0b9339c` is pinned by `snapshot/norm-gate-attribution-2026-12-11`.

## Factorial control and geometry oracle

For each fixed candidate Z and reference Y, compare the pre-coin source radius r with the actual error ||Z−Y||F. The latter is an unpaid reference oracle. Cross these numerators with the original closed HKZ norm witness, optimized universal MGF witness and a geometry-aware witness. Also retain direct relative-error membership and exact-candidate-norm membership separately. Exact norm with a supplied radius still uses the sufficient triangle condition (1+epsilon)r ≤ epsilon ||Z||F; it is not the direct error test.

The geometry control uses C=Z^T Z/||Z||F², nu=tr(C²) and lambda=||C||2. For s independent sign probes and t=log(1/delta), the [classical centered HKZ upper-tail expression](https://www.cs.columbia.edu/~djhsu/papers/quadratic-ecp.pdf) is c_geom=s+2sqrt(s nu t)+2 lambda t. Taking the smaller of this and the valid universal optimized constant preserves the declared risk because both thresholds are deterministic conditional on Z. This is a classical comparison, not a new tail theorem.

The producer obtains geometry from the small row Gram ZZ^T; the auditor uses singular values of Z. Both need the complete output. **Geometry here is unpaid offline information**, not a cheap runtime statistic, static weight metadata or an extra proposed receiving GEMM. Numerical eigensolves and calibration constants are not outward-certified native implementations.

All counts 1 through 127 are now replayed. A joint Hoeffding envelope covers 146,304 candidate/numerator/observer/risk/budget/count comparisons at confidence 0.99 under the independent-bank sampling interpretation. The increased comparison scope widens the intervals relative to the earlier nine-count report; historical probabilities and energies are unchanged. Nearest-even remains a control without the stochastic source certificate, and three source draws per case do not validate alpha=0.001.

## Measured distinction

Use the strict encoded A8/5% setting with source alpha=probe delta=0.001 and paired-reference price one. The table shows the first stochastic candidate, SR0, using the original radius. Costs are the best conditional cost over legal encoded counts. Each interval endpoint is minimized separately; minimizing counts are retained, so these are bounds on the optimum rather than necessarily one fixed action's interval.

| Case | Radius / actual error | Radius with exact candidate norm admits? | Universal witness optimum, lower / observed / upper | Geometry oracle optimum, lower / observed / upper |
|---|---:|:---:|---|---|
| ConvNeXt case00 | 1.786 | No | 1.181284 / 1.250000 / 1.250000 | 1.181284 / 1.250000 / 1.250000 |
| ConvNeXt case01 | 1.800 | No | 1.181284 / 1.250000 / 1.250000 | 1.181284 / 1.250000 / 1.250000 |
| SANA case02, block0 | 3.001 | Yes | 1.014152 / 1.057971 / 1.057971 | 1.014152 / 1.057971 / 1.057971 |
| SANA case03, block14 | 1.845 | No | 1.014152 / 1.057971 / 1.057971 | 1.014152 / 1.057971 / 1.057971 |
| SANA case04, block27 | 2.822 | No | 1.014152 / 1.057971 / 1.057971 | 1.014152 / 1.057971 / 1.057971 |
| SANA case05, block0 | 2.551 | Yes | 1.014152 / 1.057971 / 1.057971 | 0.579710 / 0.612404 / 0.656223 |
| SANA case06, block14 | 1.901 | No | 1.014152 / 1.057971 / 1.057971 | 1.014152 / 1.057971 / 1.057971 |
| SANA case07, block27 | 2.720 | No | 1.014152 / 1.057971 / 1.057971 | 1.014152 / 1.057971 / 1.057971 |

This closes the unsampled-count gap for the original universal encoded observer on these fixed candidates: its simultaneous lower optimum costs remain above one across every legal count. It does not exclude other probe laws or future source draws.

Geometry information rescues case05. At count42, SR0 admission rises from 0 to 954 of 1,024 using the same banks. Its nu is 0.129286 and largest eigenvalue fraction 0.260896, instead of the universal worst-case values one. SR1/SR2 admit 955/967 banks; the nearest-even control admits 954. Yet case02 is still rejected even though an exact norm would admit: the remaining finite-observation loss matters there too.

The source-radius/geometry oracle gives an SR0 SANA family always-probe optimum interval 0.941745 / 0.983710 / 0.991013. Ideal selective acquisition gives 0.929952 / 0.935401 / 0.942704, with no additional gain from per-case count choice in this summary. These are conditional issue-cost opportunities before the cost of obtaining geometry or selecting acquisition. They are not deployable savings.

## The numerator is a separate bottleneck

With the actual-error oracle, SR0 SANA family selective cost becomes 0.788789 / 0.789855 / 0.811764 even with the universal witness. Combining actual error and geometry gives 0.608150 / 0.622757 / 0.666575. For ConvNeXt, actual error plus geometry gives 0.500000 / 0.500000 / 0.568716, whereas retaining the source radius gives no opportunity. Both oracles are unpaid; their apparent benefit cannot be attributed to an implemented observer.

Thus a better denominator alone does not repair most selected cases. Among the 24 stochastic candidates the radius-to-error ratios are roughly 1.79–3.00; these are finite captured observations, not proof that the radius can safely be divided by such a factor. The data motivate comparing the cost of direct residual observations with the cost of a more informative source bound. Actual error must not simply be inserted into a runtime policy.

Any direct residual sketch has prior-art counterparts in randomized matrix-product verification. A useful next mechanism needs a matched finite law, upper error witness, lower reference-norm witness and complete native cost model. In particular, an upper-tail norm theorem cannot automatically supply the lower-tail information needed for an upper error estimate. No new controller or new probability inequality is established by this attribution experiment.

## Evidence and limits

All numerator/observer/risk/budget/count decisions, confidence intervals, spectra, constants and energy mean/variance/minimum/maximum summaries are retained. The complete candidate outputs and seeds remain in the input capsule, so raw all-count energies need not be duplicated. Family arrays preserve fixed-count and per-case-count acquisition optima; their minimizing counts and separately optimized interval endpoints are explicit.

The 465,207-byte result capsule and exact reconstructible log are available in [complete evidence](statistics/2026-12-11-norm-gate-attribution/README.md). Producer/auditor RSS were 106,160/110,480 KiB and wall times 14.99/16.28 seconds on the hosted runner, never target-device timings. No new parameters, models, local numerical job, cache or artifact upload was used. Whole-network quality, native arithmetic validity and energy remain unmeasured.
