# Convolution packet omission before a normalized readout

The replay inserts a common RMS normalization between the spatial
ReLU and the linear pair readout in the [local-cutoff experiment](../2026-12-16-conv-local-cutoff/README.md).
The full and partial spatial vectors each compute their own denominator.
The readout uses real arithmetic with epsilon \(2^{-20}\). In the
per-coordinate model the vector is rounded to a 24-bit significand
before normalization. Captured SANA/LTX activations, synthetic
filters, biases, both hardware convolution mappings and all 98,304
archived scheduling configurations stay the same.

A packet that disappears in the linear readout can still change
the denominator. If the two projected vectors agree and are nonzero,
the relative error is the absolute change from one in
\(\sqrt{E_{\rm full}/E_{\rm partial}}\), where each mass is the
squared norm of its spatial vector plus the number of coordinates
times epsilon. The replay compares exact integer inequalities and
checks them against a separate high-precision square-root evaluation.
It also reconstructs the energy difference using the orthogonal pair
coordinate discarded by the linear numerator.

The structural gate retains the old observation deadlines and requires
zero packet gain at every active site. Replaying a restricted schedule
allows a later decision to use an observation already delivered by
its individual cutoff. Its arithmetic check requires identical input
vectors to RMS.

| Mapping and readout | Original schedules with omissions | Exactly preserved after RMS | Within relative tolerance 1/64 | Structural gate finishes sooner than baseline |
| --- | ---: | ---: | ---: | ---: |
| Winograd, ordinary ReLU contrast, fused | 974 | 0 | 46 | 0 |
| Winograd, ordinary ReLU sum, fused | 974 | 0 | 974 | 0 |
| im2col, shifted ReLU contrast, separate rounding | 110 | 110 | 110 | 94 |
| Winograd, shifted ReLU contrast, separate rounding | 118 | 118 | 118 | 88 |

These are schedule settings, including multiple timings for some
omitted subsets. The first two rows contain 80 and 64 distinct
arithmetic reconstructions with omissions. At tolerance 1/256,
21 and 694 schedule settings respectively pass the realized check.
The same structural counts hold for the shifted sum and for the
fused shifted readouts. Unshifted im2col and separately rounded
unshifted Winograd had no omissions under the old test.

For one SANA/16 tile the original four-plane contrast omission
would finish at 100 instead of 112 model ticks, with the same
unscaled contrast. Recomputing the denominator makes the normalized
output approximately 41.86 times the reference. The structural
gate retains all four planes. For the unshifted sum the worst
observed relative error is about 1.55%. A shifted LTX-128 tile
preserves the reduction from 176 to 149 model ticks for im2col
and from 112 to 109 for Winograd at the specified service rate
and with the imposed shifted ReLU fixture.

The timing model covers matrix packet completion under the prior
service and observer assumptions. The RMS block is the same in
all compared alternatives and its execution and cost are outside
the recorded matrix completion ticks. The realized tolerance
checks are diagnostic. Only the structural rule uses information
available to the scheduled decision, and no energy or neural-network
task accuracy is measured. The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49855584281)
and [archive index](index.json) bind the input traces, program and
outputs.
