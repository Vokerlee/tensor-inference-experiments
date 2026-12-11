# Finite arithmetic removes the remaining generic-gate margin

The fixed-count generic controller's six-group issue index rises from
**0.965207 to 0.996457** after explicit receiving arithmetic, outward scalar
operations and exact dyadic calibration replace the earlier ideal-product /
FP64 decision diagnostic. At the declared programming price 0.1, fresh
row-oriented preparation costs **1.014665–1.023389**; a sealed two-visit
column pool costs **1.002055–1.010779**. Thus neither scenario improves on
the high baseline in this test, even before additional vector scheduling.

The serialized uniform 128-lane primitive scenario gives **1.525921** for
fresh row preparation before programming. This is a declared work scenario,
not measured accelerator time, energy or an impossibility result for fused
hardware. The present implementation does not justify a full-model campaign.

## Executed and retained evidence

[Run 48885255215](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48885255215)
passed **15 tests without warnings** at immutable source
`d9dc31b997d5b548f89c17a1247605057b03c302`, tag
`snapshot/native-generic-gate-2026-12-12`. Independent replay checked:

- 319,488 receiving output words, including signed-zero bit patterns;
- 16 exact kernel-error Frobenius enclosures, two per saved group;
- 228 upward static weight-norm descriptors;
- 1,024 decisions, their reported scalar work and all preparation/program costs.

The [complete evidence](statistics/2026-12-12-native-generic-gate/)
retains all native outputs, decisions, bounds, enabled/served flags, four
tolerances, two risk scopes, sixteen old banks and six preparation scenarios.
Its 1,105,494-byte capsule has SHA-256
`065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07`.

Four immutable parameter ranges totaling 20,496,384 bytes were fetched only
on the standard bounded hosted CPU runner. No model execution, new activation
capture or new sign bank was used. No local numerical job or parameter
download was performed. Hosted wall times are reproducibility information,
not target-hardware performance.

Initial and provenance-control runs also passed. Their complete logs and
embedded capsules are retained. All eight complete case NPZ files are
byte-identical across the three runs. Later changes added explicit candidate
identity checks and exact discrepancy records; they did not alter decisions
or prices. The final discrepancy computation uses a common integer lattice,
avoiding an assumption that subtracting arbitrary FP32 values in FP64 is exact.

## Explicit receiving arithmetic

Let X be the BF16-exact source, W the same complete-domain POT W8 weight
matrix used by the parent studies, and Q its nearest A8 source candidate.
The new source quantizer is checked exactly against the retained quantizer.
Both paths use identical fixed W, isolating activation precision rather than
claiming fidelity to the original unquantized checkpoint.

**HIGH:** BF16 products are exactly representable in FP32 within the checked
normal range. Each K128 tile accumulates products in a specified order in
FP32. Tile results are then merged in order in FP32.

**LOW:** K256 signed-eight-bit tile products accumulate exactly in INT32.
Their absolute partial sums are bounded by `256*127² < 2²⁴`, so conversion
to FP32 is exact. POT reconstruction is exact within the normal range,
followed by ordered FP32 tile merges. This integer K256 mode is a proposed
hardware mode; support for FP8 does not establish support for INT8.

The auditor evaluates HIGH through FP32 cumulative-sum arrays rather than
the producer's per-coordinate updates, and LOW through independent INT64
products. A second integer-lattice oracle computes exact real products and
exact squared kernel errors. No custom-device equivalence is inferred.

The full HIGH product is offline ground truth. The runtime controller still
uses the retained direct residual observation of `(Q-X)WᵀR`; it does not
execute an additional complete reference GEMM to decide precision.

## Bridge from source quantization to emitted results

Write Y for the emitted HIGH result, Z for the emitted LOW result, and
E = (Q-X)Wᵀ for the ideal source-induced error. Upper radii rhoH and rhoL
bound the respective deviations from XWᵀ and QWᵀ. Consequently

`||Z-Y||F <= ||E||F + rhoH + rhoL`.

For `gamma_t = t*u/(1-t*u)`, `u=2⁻²⁴`, H K128 blocks and J K256 blocks,
the declared sufficient radii use

`rhoH = (gamma_128 + gamma_H + gamma_128*gamma_H)
        * sum_g ||X_g||F ||W_g||F`,

`rhoL = gamma_J * sum_g ||Q_g||F ||W_g||F`.

Actual scalar implementations enclose these expressions upward. Static
weight norms come from exact integer code-square sums and POT exponents.
Live source norms use explicit balanced FP32 square/sum trees with standard
rounding-depth allowances and outward corrections. Overflow, underflow or
an unsupported arithmetic domain cannot certify a low-precision admission.

The observer radius is also computed by explicit binary32 operations from
current quantizer half-steps and prepared digit maxima. It encloses the
parent's exact rational known-step allowance for every saved bank. Fractions
and arbitrary integers belong to offline checks and metadata preparation,
not a proposed arbitrary-precision runtime unit.

## Exact offline calibration and native decision

For s=63 independent conditional sign directions, the classical generic
two-moment lower-tail control needs no source Gram or operator norm query.
The source and candidate must be fixed before the current probe coins.
The same iid-sign assumption as the parent study remains explicit; the
sixteen retained PCG64 banks do not certify a native RNG or feedback reuse.

A power-of-two resolution L=256 gives an exact FP32 lower summed threshold
`c=3j/L`. For `q=j/(Ls)`, its Chernoff tail raised to L is the rational

`(Ls)^j * (2Ls)^(Ls-j) / [(3j)^j * (3(Ls-j))^(Ls-j)]`.

An offline integer comparison with delta^L selects the largest passing j.
Independent replay also rejects the next table entry. The resulting c is
**30.94921875** at delta=0.01 and **20.26171875** at delta=0.01/64.
This is classical Chernoff algebra and implementation validation, not a
new probability theorem or per-network activation calibration.

With an upper native observation norm, upper observer radius rhoObs,
upper kernel radius rhoK, and lower emitted-candidate norm zLower, the
outward native gate tests

`sqrt_up((obsUpper + rhoObs)² / c) + rhoK
    <= (epsilon/(1+epsilon))_down * zLower`.

Only fixed-count decisions are made. The entire candidate and complete
prepared 63-direction bank are paid. There is no post-observation tuning
of probe count, tolerance, seed or rank.

## Results at 5% and invocation-union risk

SANA uses the previously declared per-group risk 0.01/64. Admissions out
of sixteen saved banks are:

| Group | Prior diagnostic gate | Finite native gate |
|---|---:|---:|
|02|16|16|
|03|16|16|
|04|5|2|
|05|16|16|
|06|1|1|
|07|16|16|

The combined changes remove three admissions in group 04. This is not an
attribution to one rounding site or a claim that the actual kernel error
alone caused every changed decision.

| Preparation | Issue index | Issue plus program at price 0.1 |
|---|---:|---:|
|Fresh row RᵀW|0.996457|1.014665–1.023389|
|Fresh column WᵀR|1.057216|1.063468–1.072192|
|Sealed column pool, two consumed visits|0.996075|1.002055–1.010779|
|Column pool, one consumed visit and unused tail|1.057216|1.063468–1.072192|
|Sealed row pool, two consumed visits|0.996457|1.008415–1.017139|

Always-low A8 remains the strong softer-contract control: issue ratio
**12/23**, meeting the frozen local 5% comparison on these captures. The
adaptive controller does not outperform that corpus baseline. No inaccurate
admission was observed in the saved tests, but sixteen fixed trials are not
an empirical distributional failure guarantee.

The two ConvNeXt controls are geometrically OFF before runtime observation;
their diagnostic quality flags do not mean a low path was served. Each SANA
archive contains one real 16-row group from an M1024 invocation. The other
63 groups are neither measured nor replicated, so the aggregate is a
six-group descriptive mean, not a complete-invocation accuracy or cost result.

## Scalar work, limits and interpretation

A SANA group's explicit source, candidate and output norms require 110,629
reported scalar multiplications and 110,592 additions before its bank-specific
allowance and decision. The complete reported per-trial dynamic work is
**67.771437 primitive operations per high array issue**. Uniformly serializing
these operations over 128 one-cycle lanes adds approximately 0.529464 to the
issue index, giving 1.525921 for fresh row preparation before programming.

This scalar scenario treats adds, multiplies, division, roots, ulp steps and
comparisons uniformly only to expose sensitivity. Actual latencies, lane
counts, overlap and fusion are unknown. Traffic counters describe the explicit
materialized FP32 reduction implementation; BF16 stream widening, register
trees or dedicated statistics hardware can change them. They are not a
hardware lower bound.

Common source quantization, bank digit encoding, RNG, static descriptor
preparation, full data-port scheduling and capacity interactions are additional
unpriced work. Counting their true costs cannot establish a saving for the
already losing declared scenarios. Conversely this screen does not exclude
a different fused observation design, quality contract or numerical action.

Finite source-error control, emitted numerical accuracy, final network quality
and energy are distinct requirements. This experiment supplies a concrete
finite-arithmetic bridge and a negative cost result for one implementation.
It does not establish a novel estimator, practical energy improvement or a
selected general research solution.
