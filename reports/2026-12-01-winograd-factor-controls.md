# F4 factor controls and a scale-observer boundary effect

## Matched full-decoder interventions

Four previously captured SANA Sprint inputs are replayed through the complete
DC-AE decoder. The same 24 eligible 3x3 convolutions change in every factor
case. They share FP32 Winograd transformations, inverse arithmetic and K256
partial-product accumulation order. Output tiles return to BF16. Independent
switches enable INT8 representations for transformed activations and weights;
source quantization before the transform is disabled.

| Case | Image PSNR to native reference, dB |
|---|---:|
| Unquantized transformed coefficients | 51.134502 |
| INT8 activations, unquantized weights | 32.107646 |
| Unquantized activations, INT8 weights | 33.135831 |
| Both INT8, direct exponent observer | 30.139039 |
| Both INT8, legacy log observer | 30.139723 |

Each row uses four complete decodes. Both factor interventions substantially
change the result in this configuration. Improving source statistics alone
cannot remove errors introduced by the prepared transformed-weight
representation. These are whole-network counterfactuals: their output errors
need not add, and the rows are not independent local error components.

The unquantized row is a numerical FP32 control, not a physical FP32 K256
array mode or an exact-real reference. Separate comparison runs do not propose
additional candidate GEMMs inside a deployed runtime controller. Weights use
the existing per-column/K256 power-of-two representation; current activation
scales are also powers of two. This deliberately does not establish that all
INT8 formats fail. Finer scale formats are an important comparison baseline.

## Similar PSNR does not establish the same quantized trajectory

The historical integer control computes the activation exponent as
`ceil(log2(maximum / 127))` in FP32. The newer direct observer obtains the
binary exponent and checks the containing power-of-two grid. Near a rounding
boundary these computations can select different exponents.

A concrete FP32 witness is the next representable number above 2032:
`2032.0001220703125`. The direct rule selects exponent 5; the log calculation
returns exponent 4. In a vector whose receiving weight ignores that maximum
but selects another coordinate equal to 17, the corresponding quantized
outputs are 32 and 16. The unit test preserves this witness. It illustrates
a specified numerical observer difference, not a new instability theorem.

Restoring only the legacy observer in the matched product control recovers
the historical full-decoder raw and image arrays **bit for bit**, including
the aggregate NPZ container. This rules out a required product-graph change
as the explanation for their difference in these trials.

Direct and legacy observers have very similar aggregate PSNR, but their raw
outputs differ with RMSE `0.0036169347` and maximum absolute difference
`0.58984375`; converted-image RMSE is `0.0018135178`. The raw relative MSE
between these paths is `3.3073016692e-5`. Thus a nearly unchanged scalar
quality score cannot certify the same numerical path. Declare the observer
contract explicitly when comparing adaptive implementations. Neither observer
is claimed to give uniformly better network quality.

## Evidence and validation

Three clean-source campaigns are preserved:

- Historical post-transform INT8 control: `f0eef5850574698083ee24fb28c584192576b04e`.
- Matched four-factor controls: `5a587d0b089be0dc5f1cc05916d43afaba1d220f`.
- Legacy-observer intervention: `b2a91ab40b049b20c7b9aa45dd2f122e8f20d95f`.

All exact numerical commits and the independent auditor are reachable through
the pushed tag `snapshot/winograd-factor-controls-2026-12-01`. The unchanged
engine is `9c2c28692c37680d9707e3f3c601418af67579ce`.

The archive `statistics/2026-12-01-winograd-factor-controls` preserves three
reports and 43 logical attachments, including aggregate and durable per-input
arrays, preparation evidence, captured inputs and logs. Content deduplication
reduces this to 36 physical attachments. An independent audit recomputes nine
case metrics, 36 per-input metrics and ten raw/image contrasts. It verifies
17/11/11 declared numerical script hashes, native capture agreement, BF16
image conversion, factor/call coverage and reference-work counters.

Fresh restoration checks durable containers against their aggregate slices
and rechecks numerical metrics and exact historical/legacy agreement. Hash
verification covers declared scripts, not every transitive dependency.

```sh
.venv/bin/python scripts/winograd_factor_decoder.py \
    --inputs results/decoder-inputs-holdout-20261123 --count 4 \
    --output results/f4-factor-reproduction
.venv/bin/python scripts/winograd_factor_decoder.py \
    --inputs results/decoder-inputs-holdout-20261123 --count 4 \
    --case f4-both8 --observer legacy-log \
    --output results/f4-factor-legacy-reproduction
.venv/bin/python scripts/report_winograd_factors.py \
    --archive reports/statistics/2026-12-01-winograd-factor-controls \
    --output results/f4-factor-independent-audit
```

Archived capture data restore the inputs required by these commands. The
observations use reused development inputs; they do not establish perceptual
or generation-task acceptance. FP32 software work and CUDA time do not measure
target-chip timing, traffic or energy. A close same-source F4 integer/FP32
alignment control is documented separately; it must not be used to attribute
all quantization error to scale reconciliation.
