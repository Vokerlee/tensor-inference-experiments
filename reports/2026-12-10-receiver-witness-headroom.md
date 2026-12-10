# Global receiver-norm bounds miss most feasible activation decisions

On 20 saved matrix panels, even an unavailable exact output-norm denominator
does not make the tested global operator-norm error bound sufficiently
selective. A lower-bound denominator observer cannot improve that ceiling.
The result concerns this bound and corpus; it does not rule out other
observers, quantizers or error contracts.

## Matched numerical comparison

The corpus contains 1888 rows: 256 from two ConvNeXtV2 inputs, 96 from six
SANA-Sprint projection cases, and 1536 from twelve LTX projection cases.
Each case selects 128 output columns and retains its full actual reduction
dimension. Rows are saved subsets, not independent task benchmarks.

Weights are quantized once to power-of-two INT8 per reduction group/output
panel and held identical across activation choices. Every source uses a BF16
baseline; originally FP32 vision inputs are explicitly cast first. The target
is this fixed reconstructed-weight/BF16-input product, not the original network.
Bias and whole-network effects are outside the primitive comparison.

Activation candidates use current-row/group power-of-two A4/A6/A8 rounding.
Compare actual output error with the global operator-norm numerator times
input-residual norm. Both gates use the same true reference-output denominator.
The ideal spectral norm is obtained numerically in FP64; a second bound uses
the Gram matrix's absolute row-sum maximum. Neither is a deployed finite-word
controller or a proof about native arithmetic.

## Results at 5% relative local-output budget

| Family | Rows | Actually feasible A6 | Actually feasible A8 | Ideal global-bound A8 admissions | Row-sum-bound A8 admissions |
|---|---:|---:|---:|---:|---:|
| ConvNeXtV2 | 256 | 12 | 252 | 0 | 0 |
| SANA-Sprint | 96 | 28 | 96 | 1 | 0 |
| LTX | 1536 | 1023 | 1416 | 57 | 0 |

At the prespecified 0.5%, 1% and 2% budgets, the ideal global-bound gate admits
zero candidates in every family. Actual feasible A8 counts across all families
are 163, 977 and 1277, respectively. All observed A4 candidates fail the tested
budgets. The complete evidence also retains the best fixed precision for each
case's saved rows; an all-BF16 baseline must not replace a feasible fixed A8/A6
control when assessing an adaptive policy.

## Interpretation and replay

An estimated lower denominator cannot exceed the true denominator. Thus improving
only that estimate cannot recover opportunities already missed with the true
one. This diagnoses the tested numerator's conservatism; it does not establish
an information lower bound for all possible decisions.

The [evidence capsule](statistics/2026-12-10-receiver-witness/README.md) retains
all row-level error/residual/reference norms, Gram matrices, source/weight scale
exponents, selected indices and source identities. A separate Torch FP64 auditor
reconstructed every owned source/weight panel, quantizer and decision with
independently implemented scale selection. Numerical comparisons use a declared
tolerance; acceptance decisions are compared exactly without extra slack.

Portable capsule replay checks the saved statistics and decisions, not raw
matrix products: raw model weights/activation inputs are not duplicated in the
capsule. The complete-input replay requires the original hash-bound owned inputs.
Both levels of evidence are labelled separately.

A4/A6 labels do not imply extra array throughput when decoded to an INT8 path.
No native cycles, full-network quality, energy saving or new quantization
algorithm is demonstrated. No new models or captures were downloaded.
