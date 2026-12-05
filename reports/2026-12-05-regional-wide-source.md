# Wider pre-transform source precision improves error and increases digit work

Increasing regional source precision from 8 to 9–11 bits lowers pooled frozen
operator error with the same prepared W8 weights. Source high-digit density and
forced-F2 obligations grow substantially. This screen therefore identifies a
numerical tradeoff, not a selected runtime policy or an energy improvement.

## Numerical contract

The same 48 captured SANA DC-AE operators are used, with 16 regions per operator
and two original inputs. Current absmax over each 6-by-6 region and live K group
sets a symmetric 8/9/10/11-bit source grid. FP32 division and nearest-even rounding
match the original regional linear8 convention, including gradual underflow.
Prepared W8 still uses the original kernel-wide scale per output/K group.

A separate INT32 source representation is used; existing INT8-only Winograd and
packet guards are unchanged. An offline exact binary64 direct spatial oracle
computes each integer group result. Retirement applies the source scale, then
the weight scale in FP32, sums K groups in order and adds bias. Every eight-bit
integer group, scale and final FP32 output matches the original regional result.
No additional receiving product chooses a runtime precision or path.

The separately tested range module retains shared variables through the fixed
offset-free integer F2 inverse. It bounds every inverse subset sum by
48 times K times the source limit times the weight limit; digit reconstruction
and endpoint restoration are checked separately. It establishes arithmetic
headroom for A11W8 at K256. This does not implement a wider array executor,
packet decoder, affine correction or cross-group integer accumulation.

## Complete pooled and per-operator results

Relative L2 is the square root of summed squared error divided by summed
reference squared energy. Both sums use all operators within that input.

| Regional source bits | Relative L2, input 0 / 1 | Source high-digit nonzeros, input 0 / 1 | Forced-F2 vectors, input 0 / 1 | Operators beating post-A10W8, input 0 / 1 |
|---|---:|---:|---:|---:|
| 8 | 0.014056 / 0.014027 | 20980 / 22387 | 220986 / 224579 | 0 / 0 |
| 9 | 0.011863 / 0.011944 | 100005 / 113001 | 278654 / 284150 | 8 / 6 |
| 10 | 0.011304 / 0.011391 | 394632 / 443699 | 325834 / 332630 | 13 / 13 |
| 11 | 0.011140 / 0.011244 | 1143753 / 1244442 | 358946 / 360658 | 15 / 15 |

There are 8945664 transformed source values per input. High-digit density rises
from 0.235/0.250% at eight bits to 12.786/13.911% at eleven bits. High-part vector
counts rise from 5142/5514 to 29730/30233. Scalar density and active-vector
occupancy remain different quantities.

The recorded vector counts sum all nonempty source/weight digit pairs for forced
F2. They are presence-derived obligations, not executed array calls. They omit
direct fallback, whereas the old regional8 selected route executed
203591/207966 vectors. Compare like-for-like selectors before drawing a service
conclusion. More precision fitting in the same two-digit representation does
not imply the same occupancy or issued work.

The existing post-A10W8 control has pooled error 0.012748/0.012110 and actually
executes 221824 vectors per input. Regional9 improves that pooled error but
only 14 of 48 individual operators. Post-A9W9 remains more accurate in the
pooled comparison at 0.009403/0.009043, with more digit products. Stronger
one-sided post-transform precision still needs evaluation: its upper code range
may grow within the same two-digit service class. The present screen does not
establish a complete quality/resource frontier.

## Verification and scope

Public source `bf635cf8` produced the screen; independent source `a889ca81`
regenerated 35389440 integer values, 18087936 FP32 values and 192 metrics. It
uses a sliding full4x4 spatial oracle, independent quantization/transform code,
and independent scale retirement and presence calculations. It imports no new
producer encoder, evaluator or statistics helpers; the original input loader
and separately tested symbolic range bounds are shared.

Forty affected tests pass, including extreme signed wide inputs, exact INT64
checks, K tails, subnormal/zero rows and corruption of identities or statistics.
Maximum RSS is 804576 KiB native and 752836 KiB audit. All jobs used two CPU
threads, bounded memory and cached inputs. CPU duration is not target runtime.

The [capsule](statistics/2026-12-05-regional-wide-source/README.md) retains all
per-region statistics, full fingerprints, logs and terminal commands. The inputs
are reused discovery conditions, not an independent holdout. Complete-network
quality, current-statistic cost, source/bank codecs, transforms, operand/result
lifetimes and hardware energy are outside this numerical screen.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_regional_wide_source.py \
  --regional results/spatial-linear-linear-quality-20261205/report.json \
  --precision results/winograd-post-precision-v2-20261205/report.json \
  --output results/regional-wide-source-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_regional_wide_source.py \
  --source results/regional-wide-source-replay/report.json \
  --output results/regional-wide-source-audit-replay
```
