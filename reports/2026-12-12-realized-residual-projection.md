# Correct the joint result using the realized residual

On the unchanged quarter-grid identity fixture, joint output projection
improves 984 of 3,969 coarse-group results, compared with 408 for the earlier
pre-output bias correction. It never worsens the exact local squared error
in the complete finite test. Correcting two receiving projections separately
can worsen their product, even when each correction improves its own input.
These are constructed tests of an information mechanism, not neural-network
prevalence, a new general projection theorem or a measured hardware advantage.

## Executed evidence

[Run 48915656106](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48915656106)
passed five tests and independent replay of all 17,184 pointwise records at
`db0dee6148aea049495bf8eb20b68de7ec0b4df0`. The auditor imports neither the
new correction implementation nor its producer. It checks full finite domain
coverage, residual statistics, reference intervals, controls, squared errors,
every aggregate and the separate geometry witnesses.

[Complete evidence](statistics/2026-12-12-realized-residual-projection/)
contains every rational record, report, independent audit and a losslessly
reconstructible hosted log. Capsule: 342,169 bytes, SHA-256
`d8ad09f08b139429dba788f2a6c6583e401728da67c79717bdb167dae4252b60`.
Report SHA-256:
`f60d7db0ac8acca24633789649a47927a0a51831465b69addc16dd7e4ecab2e7`.
No numerical attempt failed. No new models, weights or random draws were used.

## Information and operation

For source x and its actual quantized value q, gather the mean, minimum and
maximum of q-x in each group. Prepared receiving-weight row sums and absolute
deviations from their group means bound each receiving projection's error.
Subtract those error intervals from the already required LOW results to bound
their reference values. Apply identity or ReLU to the first interval, form the
four-corner product interval and clamp the actual useful output to that interval.

All reference products used for validation are offline oracles. The runtime
proposal requires no additional full receiving GEMM. Because it uses actual
residuals, its pointwise argument does not require independent or unbiased
rounding. The tested domains include deterministic nearest rounding, shared
and opposed rounding outcomes, a biased finite rounding law and clipping.
The exact-arithmetic model has zero device arithmetic allowance; native
receiving errors and outward endpoint construction are separate obligations.

## Complete coarse quarter-grid comparison

Each group here has only two coordinates. The two-group singleton control
exposes every coordinate and attains zero error; it is not a cheap G256 result.
Counts and weighted sums below describe overlapping artificial fixtures.

| Activation | Cases | Joint strict gains | Mean-only harmful cases | Separate-projection harmful cases | Raw summed squared error | Joint | Mean-only | Separate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | 3969 | 984 | 496 | 96 | 3555/8 | 1939/8 | 8073/32 | 1015/4 |
| ReLU | 3969 | 492 | 256 | 48 | 3555/16 | 1939/16 | 4035/32 | 1015/8 |

For identity, the previous complete bias control has summed error 1311/4.
Joint projection has lower error in 608 cases and loses none to that control on
this fixture. This finite comparison is not a universal ordering. The old
bilinear control is explicitly inapplicable to the ReLU cases.

The joint correction's exact squared-error gain is at least its squared output
movement in every record. Mean-only reconstruction can be better on some
cases, but lacks this safety property. A separate witness starts with product
2 times 0.5 = 1, equal to the reference: moving the first projection toward its
reference to 1.5 creates product error, with squared magnitude 1/16.

The opposed-coin coarse fixture gives **no correction at all** for either
activation. Across the complete domain, 5,268 records have both receiving error
intervals containing zero; the joint clamp correctly abstains in all of them.
Scalar clipping and biased-rounding exact recovery are informative controls,
not evidence of useful recovery at large reduction widths.

## Geometry can change information without improving the byte ledger

Four fixed masks have 9 or 25 active coordinates in physical widths 128 or
256. A single physical group mixes active residuals with padding zeros; its
interval contains the candidate and the correction abstains. Separating the
logical active group from known inactive coordinates recovers the exact linear
reference in these constructed cases. Static zero-weight groups can be elided.
This does not justify discarding unobserved nonzero-weight coordinates.

If the baseline already transfers only active BF16 values, the source-only
comparison is 18 versus 21 bytes for 9 values, or 50 versus 37 for 25 values,
assuming a 12-byte INT8 metadata header. The first case loses bytes. For actual
K=9 or K=25, both K128 and K256 modes require one issue unless a different
packing/dataflow is supplied. Kernel area alone is not K for a general
multichannel convolution. These are conditional accounting examples, not
measured convolution energy or throughput.

## Limits and next decision

The observer needs O(K) residual statistics, 4HG ideal coefficient values for
H paired output coordinates and G groups, and O(HG) scalar control. Coefficient
delivery, headers, ports, buffers, finite arithmetic and readiness remain paid.
A 12-byte header sharing a saturated 256-byte port cannot be transferred for
free alongside a 256-byte source packet. The 128 FP32 output values remain.

Local componentwise error reduction does not guarantee improvement after an
arbitrary downstream consumer: changing errors can change their cancellation.
The corrected stochastic law also cannot reuse an earlier moment ledger
unchanged. No native endpoint, task-quality, energy, schedule or novelty claim
is established here. Before a model campaign, test whether the same coarse
information yields any action on retained real plain-GEMM inputs. If even an
optimistic arithmetic-free interval always abstains, change the information
interface rather than repeating the same model or threshold sweep.
