# Hardware convolution comparison at a common vector receiver

The [encoded LTX archive](../2026-12-02-ltx-encoded-convolution-controls)
preserves im2col and spatial Winograd \(F(2,3)\) output tensors on
the same \(2\times4\times4\) output regions from 45 sampled learned
convolutions. Both routes use the archived INT8 operand encoding
policies, FP32 scale and accumulation, trained filters, and common
FP64 spatial reference. The lowering-specific activation and weight
codes need not coincide. The original FP32 finite outputs already
include their bias. This replay reads only the 45 output containers,
using no checkpoint or new matrix multiplication.

The local output and five diagnostic vector receivers are compared
over 232 regions (2,666,496 preactivation coordinates). Spatial
contrasts subtract disjoint adjacent-column pairs
\((x_1-x_0,x_3-x_2)\). Temporal contrasts subtract the first from
the second time step. ReLU uses zero threshold. Each vector
receiver transforms the finite outputs and common FP64 reference
separately, with binary64 arithmetic in this analysis. The receivers
are diagnostic continuations; they need not be native LTX successors.

## What changes the order

| Output comparison | Lower error with im2col | Lower error with Winograd | Reversals from the preactivation order |
| --- | ---: | ---: | ---: |
| Preactivation | 231 | 1 | — |
| ReLU | 229 | 3 | 2 |
| Horizontal contrast | 116 | 116 | 115 |
| Temporal contrast | 224 | 8 | 7 |
| ReLU, then horizontal contrast | 170 | 62 | 61 |
| ReLU, then temporal contrast | 224 | 8 | 7 |

Horizontal contrast reversals affect 29 of the 45 sampled calls.
In 107 of the 115 reversals, the larger RMS error is at least 1%
larger than the smaller one at both comparison points. With a
relative RMS budget of 1/64, after horizontal contrast only im2col
passes in 22 regions, only Winograd in 35, both in 98, and neither
in 77. Before contrast no region passes that budget only with
Winograd. These are counts of the retained regions, without
population-frequency or confidence claims.

Let \(E_j\) be the sum of squared preactivation errors in route
\(j\), and \(c_j\) the sum of error products between endpoints of
the disjoint pairs. The squared contrast error is \(E_j-2c_j\).
If \(E_a<E_b\), the order reverses exactly when
\(2(c_b-c_a)>E_b-E_a\). The replay verifies this decomposition for
both spatial and temporal contrasts, and checks its preactivation
energies against the archived energies.

For operator 43, region 2, the preactivation relative RMS is
0.763% with im2col and 1.292% with Winograd. After horizontal
contrast it is 3.385% and 1.413%, respectively. The signed
pair term \(2c_j\) cancels 34.9% of the preactivation error
energy with im2col and 96.0% with Winograd. After temporal
contrast, im2col still has the lower error. The common positive
reference energy at each cut means the reversal in order also
holds for absolute RMS errors.

## Hardware scope

On these same sampled LTX calls the [original encoded execution
ledger](../2026-12-02-ltx-encoded-convolution-controls) gives
1,010,688 dense N128 partial vectors for im2col and 454,656 for
spatial Winograd. Issue counts do not price bank stalls, operand
transforms, local accumulation, FP32 returns, or receiver service.
The [paired hardware service replay](../2026-12-17-service-duration-frontier)
accounts for those dependencies on a different finite fixture.
The [finite-format hardware replay](../2026-12-16-conv-finite-format)
also finds that tightening the admissible error changes the
fastest path. This report adds receiver-dependent numerical
ordering on learned operators. A combined claim about which path
is faster at a specified error or energy budget would require
matching the timing and learned-error replays on the same inputs.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49926263206)
verifies each source output container against its archived SHA-256,
checks the pair indexing against a constructed reversal, and
preserves per-region squared errors and cross terms.
The [index](index.json) binds the frozen inputs and replay log.
