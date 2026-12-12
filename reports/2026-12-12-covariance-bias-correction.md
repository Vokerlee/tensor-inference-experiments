# Grouped bias correction is locally safe; nearest rounding remains stronger

The full finite-probability bias interval and its shrinkage correction satisfy
the proposed exact local MSE inequality on all11,913 prespecified cases.
This verifies the arithmetic mechanism, not a practical quantizer advantage.
Ordinary same-step nearest rounding has lower summed error in every named
finite domain, even compared with an exact stochastic-bias oracle.

## Executed evidence

[Run48912412830](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48912412830)
passed four hand-exact tests at`4143b463f9dfeaf8a5cad91ea009a376da0fd1a0`.
An independent audit enumerated187,908 uniform joint coin states and verified
all11,913 cases, complete domain coverage, every recorded interval and MSE,
the independent-branch control and all summaries. The producer uses analytic
quadratic moments; the auditor directly enumerates the joint probability table
without importing the producer or correction module.

[Complete evidence](statistics/2026-12-12-covariance-bias-correction/) retains
all rational case records, harmful and strong controls, metadata/statistics,
the audit/report and the byte-exact reconstructible hosted log. Capsule264,881
bytes, SHA-256
`31e3e97b150ac8635865dba6cdd53c45e33fa51e2a409c435df14c1b93200602`.
Report SHA-256:
`17a5ddd079455a06255f9c8ffcef16ca2e3984907b8283a9646605bb2a5421ad`.
No numerical attempt failed. No model, source capture, weight or sign bank was
downloaded. Producer3.56s/40,776KiB RSS and auditor6.30s/36,264KiB are bounded
hosted-CPU reproducibility measurements, not chip performance.

## What is computed

For fixed source x and receiving rows U,V, compare y=(Ux)(Vx) with the result
after quantizing x once and reusing it for both projections. Coordinates use
independent four-symbol coins and a fixed unit quantization step. The upward
probability is truncated to a multiple of1/4; thus its conditional input bias
beta may be nonzero. These are exact finite fixtures, not a native A8 scale
selector, calibration data or a neural workload.

Prepare group sums and centered absolute deviations of U, V and c=U*V. Live
group means/ranges of x, beta and centered variance v give an interval[t-d,t+d]
containing the complete original-input output bias. The correction
`a=sign(t)*max(abs(t)-d,0)` is fixed before the coins. Subtracting a reduces
expected squared error by at least a squared, in the declared exact arithmetic.
This uses grouped scalar work rather than an extra receiving matrix product.

The covariance-only interval omits terms involving beta and is valid only when
the input law is centered. Both versions and all their failures are retained.
Generic covariance, interval and quadratic-risk arguments are established;
this experiment does not claim their novelty.

## All named finite domains

The primary grid contains all49 quarter-step source pairs,81 receiving-row
pairs and two groupings. The finer grid uses625 sixteenth-step pairs and three
fixed receiver controls, again with both groupings. A scalar grid adds225 cases.
Fine and coarse domains intentionally overlap; these counts do not estimate
neural prevalence. Zero references remain without an epsilon denominator.

| Domain / groups | Cases | Full correction improves SR | Full correction beats RNE | Full correction loses to RNE | Covariance-only guard harms |
|---|---:|---:|---:|---:|---:|
|Quarter /1|3969|1824|464|2272|0|
|Quarter /2|3969|2288|576|2160|0|
|Sixteenth controls /1|1875|953|529|1211|104|
|Sixteenth controls /2|1875|1803|683|1159|247|
|Scalar finite bias /1|225|96|44|52|12|

Full correction never harms its uncorrected stochastic baseline. Singleton
groups recover the exact bias in these small examples, but their metadata/work
can be as expensive as the receiving computation; this oracle-like control is
not presented as a cheap hardware implementation. Removing stochastic bias
does not remove its centered variance.

Unweighted summed MSE over each named domain provides a further strong control:

| Domain / groups | RNE | Full correction | Exact stochastic-bias oracle |
|---|---:|---:|---:|
|Quarter /1|3555/8|8593/8|2115/2|
|Quarter /2|3555/8|2115/2|2115/2|
|Sixteenth controls /1|8178007/16384|114008007/131072|51963/64|
|Sixteenth controls /2|8178007/16384|51963/64|51963/64|
|Scalar finite bias /1|47251/4096|71/4|71/4|

These are sums over constructed exact controls, not task scores or a training
distribution. Independent source quantization for the two branches is also
retained; it requires separate randomness/encoding/operand handling, which is
not credited as free hardware work.

## Three required negative controls

With x=(0,1/2), U=V=(1,0) and one group, the original output error is always
zero. Unguarded mean subtraction introduces MSE1/64; interval shrinkage abstains.
With x=(1/2,1/2), the same rows give stochastic MSE5/16, improved to1/4, while
RNE already gives1/16. A valid stochastic improvement can still lose badly.

For x=7/16, U=V=1 and truncated upward probability1/4, the original-reference
product bias is15/256. Subtracting the centered variance3/16 increases MSE by
27/2048. The complete finite-bias interval instead encloses the correct bias
and preserves its local MSE inequality. Original-input centering is essential.

## Cost and transfer limits

The centered version stores2HG coefficients and uses two G-term weighted
reductions per output. The full finite-bias version stores6HG coefficients and
uses ten such reductions plus scalar product/radius/shrink operations. Source
statistics, coefficient preparation, RNG, metadata reads, ports and buffering
remain paid. Fraction-based producer/oracle work is offline, not proposed
hardware. Finite coefficient rounding and the native correction subtraction
need their own allowance; this experiment does not validate an FP32 epilogue.

The architecture's256-byte LHS service,128 FP32 outputs, shared2MiB argument
and2MiB result memories constrain delivery and scheduling.64MiB general memory
is on-chip. No physical energy, complete schedule or full-network quality result
is inferred from these local expected errors.

Pure bilinear products are the stated domain. Nonlinear Q/K normalization,
SiLU/GELU gates and correlated coordinate coins need other contracts. Even
improving attention-score MSE need not improve the final attention readout.

## Necessary next control

A deterministic nearest quantizer is a degenerate finite law with variance0
and beta=Q_RNE-x. The same complete interval construction can therefore be
tested as a deterministic correction, without RNG. Its local gain guarantee
would be pointwise in exact arithmetic. That is a required stronger baseline
before claiming that stochastic correction is useful. The present evidence
does not yet test that variant or justify a new model campaign.
