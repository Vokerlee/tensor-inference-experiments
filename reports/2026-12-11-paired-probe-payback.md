# Paired observations: preparation and reuse determine the opportunity

Follow-up: [actual joint sampling](2026-12-11-paired-probe-sampling.md) verifies
that the original SANA invocation contains 1024 rows, while the 16 rows here
are only a captured cohort. It separately prices preparation owned by one
complete invocation and a union budget across its groups. Results below retain
the original per-cohort preparation scope; they do not exclude that later
within-invocation schedule.

The [previous attribution](2026-12-11-norm-gate-attribution.md) exposed separate losses from the source radius and norm witness. This screen replaces that radius by a hypothetical direct observation of the actual residual, charges both measurement streams, and includes preparation of their projection weights. It uses existing scalar error/reference energies only. No residual directions are invented and no paired probes are sampled.

[Hosted run 48821988034](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48821988034) passed ten tests, independent replay of 243,840 admission-bound pairs and 3,810 calibration constants. Immutable source `8221a7836c9f0b5760778ace62babf4c93372e8c` is tagged `snapshot/paired-probe-payback-2026-12-11`.

## Proposed measurement and its two tails

Let Y=XW^T, Z=QW^T and E=Z−Y for the same complete W8 matrix and fixed candidate Q. A sign bank R would permit skinny measurements ER^T=(Q−X)(RW)^T and YR^T=X(RW)^T. Residual checking and prepared-projection identities are established prior art, including [Gaussian Freivalds verification](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=918706). The distinction to investigate is a quantitative relative-error gate with legal finite probes, matched arithmetic and paid early acquisition.

An upper error estimate requires a **lower** energy-tail calibration ell, whereas a lower reference-norm witness requires an **upper** calibration c. The ideal exact-arithmetic gate is ||ER^T||F/sqrt(ell) ≤ epsilon ||YR^T||F/sqrt(c), with a positive reference witness. Error-tail risk delta_E and reference-tail risk delta_Y sum to the declared failure budget. Their events need not be independent, even when they share R. The candidate must be fixed independently of the current bank.

The lower-tail calibration uses a separately derived quadratic moment majorant, within the classical subject of [nonnegative Laplace-transform moment bounds](https://doi.org/10.4213/tvp2078). A normalized sign-quadratic energy T has mean one and second moment at most three. Its negative MGF is bounded by 2/3+exp(−3t)/3. For s independent probes, ell solves s D(ell/(3s) || 1/3)=log(1/delta_E), where D is binary relative entropy. A positive threshold exists under this bound only if delta_E>(2/3)^s. This is not a Gaussian lower-tail substitution or a claim that the displayed Hermite formula is quoted from Zubkov's paper.

The reference uses the previously checked optimized upper-MGF calibration. At s42 and equal split delta_E=delta_Y=0.001, ell=11.405455 and c=85.835615. These are FP64 diagnostic constants, not outward-certified native tables. The conditional error-observation contract does not require stochastic rounding; the nearest-even candidate can therefore be studied without inheriting the older stochastic-source certificate.

## Probability bounds without missing directions

Put u=||E||F², v=||Y||F² and a=epsilon² ell/c. The proposed gate compares S=||ER^T||F²−a||YR^T||F² with zero and requires a positive reference observation. Shared sign fourth moments give mean s(u−av) and variance at most 2s(u+av)². Cantelli bounds admission from above using S≤0 when u>av, and from below using the stricter event S<0 when u<av. The latter already implies a positive reference observation; a zero/zero bank is rejected. The script retains both bounds; neither is an observed acceptance rate. Actual u and v are offline inputs to this opportunity screen, not runtime decision features.

All 127 counts, four tolerances, three total-risk budgets and five prespecified error/reference allocations are preserved. Each policy must choose its count and allocation before observing its current bank. Endpoint minima may use different policies; minimizing counts and full bounds are retained. The screen does not prove a cheap acquisition selector.

## Cost ownership

The conservative schedule pays two complete-K high-precision measurement streams, then a complete low-precision candidate on acceptance or the complete reference on rejection. No useful-output reuse is credited. Signed-byte coefficient planes consume actual N128 slots: at N1152 three planes limit the count to 42, while N192 permits 63. Native inputs/scale representation, especially Q−X, still require arithmetic allowances. The low integer K256 mode is a proposal, not implied by existing FP8 support.

Let P=ceil(N/128), K_H=ceil(K/128) and K_L=ceil(K/256). The normalized issue prices before preparation are C_A=2/P+K_L/K_H and C_R=p+2/P, where p is the paired-reference price. For N192/K768, even perfect admission costs 1.5; this exact two-high-stream schedule has no opportunity. For N1152/K2880, prices are approximately 0.743961 and 1.222222 at p1, requiring admission above 46/99.

Preparing RW is itself a matrix product. A same-array issue model charges s ceil(N/128) ceil(K/128), or s/M relative to the main product. At M16/s42, fresh preparation adds 2.625 to both branches. The modeled fresh schedule fails on the selected cases even before additional costs. This excludes that preparation implementation under this issue model, not every possible preprocessing circuit.

We separately retain an unpaid prepared-bank control and hypothetical reuse over 16 or 64 same-shaped invocations. Causal validity of reuse is unproved; it is not assumed for diffusion iterations. Weight loading, digit conversion, array programming, fill/drain and physical memory energy remain unpaid. Issue counts are neither CUDA timings nor verified target cycles.

## Results at 5% and total risk 0.002

For SANA case05, the nearest-even candidate has relative error 1.064%. Its optimized count-and-risk-allocation bounds are:

| Preparation scenario | Conditional cost lower–upper, paired-reference price 1 |
|---|---|
| Unpaid prepared bank | 0.743961–0.819291 |
| Fresh same-array preparation | 2.162817–2.222222 |
| Hypothetical reuse16 | 0.837714–0.983353 |
| Hypothetical reuse64 | 0.767401–0.860306 |

For the SANA family with nearest-even candidates, best-split selective-acquisition bounds are 0.871981–0.941033 without preparation, 1–1 with fresh preparation, 0.947206–0.995720 with reuse16 and 0.891532–0.954705 with reuse64. These are analytic conditional opportunities before unpaid work, rather than measurements of a deployed policy. The tiny reuse16 upper-margin is particularly vulnerable to omitted costs.

The stochastic variants have weaker bounds. At unpaid preparation the three SANA selective upper costs are about 0.998334, 0.995352 and 0.998862; with reuse16 or reuse64 their upper bounds reach the baseline one. This is inconclusive, not proof that their actual admission cannot save work. ConvNeXt has no opportunity for this two-high-stream schedule even with ideal preparation. Other tolerances, risk budgets, allocations and paired-reference prices remain in the capsule.

At SANA s42, projection weights occupy 725,760 BF16 bytes, the modeled high-phase argument footprint is 956,160 bytes and two physical FP32 result streams occupy 16,384 bytes. These fit the declared 2 MiB argument/result capacities. Capacity fit does not prove enough ports, throughput or energy benefit; source retention and data movement remain explicit obligations.

## Next discriminating work

The remaining prepared/reused-bank window justifies actual joint residual/reference sampling, initially with the existing nearest-even and stochastic candidates as controls. Only missing reference output rows need to be acquired from the already pinned source/weight intervals; saved scalar norms alone cannot reconstruct residual directions. No new neural model or inference campaign is required.

A deployment needs a causal bank schedule: feedforward node inputs may be independent of that node's bank under explicit dependency assumptions, while recurrent or diffusion inputs can depend on previous decisions using the same bank. Distinct time-node banks, preparation and storage/loading must be priced. Hardware randomized checkers already exist; the relative approximation contract and whole cost, not the checker name, are the comparison questions.

[Complete evidence](statistics/2026-12-11-paired-probe-payback/README.md) retains the 775,547-byte capsule and exact reconstructible log. Producer/auditor RSS were 89,980/96,172 KiB and wall times 0.89/0.97 seconds on the hosted runner, strictly reproduction resources. No paired law, reuse contract, native arithmetic, final neural-network quality or hardware energy has yet been validated. No local numerical job, new parameter download, model cache or artifact upload occurred.
