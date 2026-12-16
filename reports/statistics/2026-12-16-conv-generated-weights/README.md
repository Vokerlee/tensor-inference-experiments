# Generated low-bit Winograd weights on archived fragments

Use six archived SANA decoder calls, 128 existing sampled channel/filter
pairs per call and two source patches per pair. The reference weights
are the fixed spatial8 kernels reconstructed from a prior archive.
There is no original floating-weight reconstruction or new model run.
Each received value is one channel's contribution to a 2-by-2 tile,
with an imposed ReLU as a common downstream test.

## Compared weight and activation paths

For each filter choose the minimum power-of-two step in reference
units covering all nine spatial and twelve one-axis transformed
coefficients without clipping. Test symmetric weight limits 7 and
127. Spatial nearest-even rounding is the direct baseline. The
parity path adjusts at most one tap by one code per horizontal row
and generates the two middle transform codes with exact division by
two. The half-step path preserves the original spatial codes when all
four transformed codes fit at half the original step, and falls back
to the parity path otherwise. Incoming activations use INT4, with
a power-of-two step from the current input or transformed patch.

The common-source control rounds the activation at the shared logical
input and then uses exact transforms and arithmetic. The independent
verifier establishes equal direct and generated-Winograd outputs for
the same compatible weights under that control. A second path rounds
the native-domain transformed activation to INT4 before the matrix
product. This path can change outputs even with exactly compatible
weights. All other arithmetic is exact in this experiment. The direct
control remains source-rounded.

## Results

The verifier checked 1,536 filter/format combinations and 3,072
captured-source comparisons (each checks both placements and the
three weight policies where applicable). Counts per weight limit:

| Weight limit | Filters | Gain from half-step viability, filters | Parity repair in at least one row, filters | Independently rounded middle-code mismatch, rows |
| --- | ---: | ---: | ---: | ---: |
| INT4 symmetric 7 | 768 | 106 | 630 | 557 / 2,304 |
| INT8 symmetric 127 | 768 | 74 | 135 | 131 / 2,304 |

Half-step viability means original spatial codes can be reused, not
that the error after the receiver decreases. The proportions apply to
sampled individual filters with individual steps. A hardware weight
block with a common scale has a stricter joint gate.

Pooled relative L2 errors after ReLU (square root of total squared error
normalized by total squared reference response):

| Weight limit | Spatial, common | Parity, common | Half-or-parity, common | Parity, transform-rounded | Half-or-parity, transform-rounded |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT4 symmetric 7 | 9.2813% | 9.3493% | 9.3871% | 9.5703% | 9.6355% |
| INT8 symmetric 127 | 4.5765% | 4.5735% | 4.5735% | 5.0485% | 5.0485% |

In the INT4 weight sample, avoiding parity changes where half-step fits
slightly raises pooled error after ReLU. Code preservation and receiver
error are different objectives. At INT8 weight width the two compatible
policies are nearly tied. The still-INT4 activation path contributes to
the reported error. The archive retains pre-ReLU squared errors as well.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49703049345)
checks the same captured patches and exact prepared weights, the local
parity minima, minimum step, no clipping, common-source equivalence,
raw and ReLU errors, and two corrupted records. No full-layer, network,
LTX numeric, physical latency or energy result follows from this sample.
