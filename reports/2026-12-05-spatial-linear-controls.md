# Current linear scales recover quality at additional digit work

Separating source and weight scales changes the quality/work frontier of the
[regional integer F2 executor](2026-12-05-spatial-digit-quality.md). Current
linear scales on both operands reduce pooled frozen-operator relative L2 from
0.019875/0.019544 to 0.014056/0.014027 on the two retained inputs. They also
increase actual issued matrix vectors from 192402/195175 to 203591/207966.
These are complete local outputs for the same 48 captured operators, not a
modified-network or image-quality result.

## Matched encodings and execution

The source retains one scale per current 6×6 region and live channel group
of at most 256 channels. Each output column has one prepared weight scale over
that group's nine kernel taps. A linear scale is FP32 absmax/127; zero groups
use one, and positive underflow is clamped to the least positive FP32 subnormal.
FP32 normalization and nearest-even rounding produce symmetric INT8 codes.
No activation calibration, clipping or learned transform is used. None of the
measured groups needed the underflow clamp.

Every changed code set receives fresh low/high digits, actual compacted matrix
products, identical-code direct fallbacks and independently regenerated work
counts. Old POT masks are reused only when both operands retain their original
POT encoding. Group outputs are reconstructed and inversely transformed in
INT32. With either linear operand, retirement performs FP32(integer) times the
source step, then times the weight step, followed by ordered group accumulation
and final bias. Combining the two steps first is a different rounding graph.

## Quality and matrix work

Errors pool squared output differences and reference energies across the 24
operators per input; they do not average layer relative errors. Vector counts
include all executed low/high products and direct fallbacks at K256/N128.

| Source / weights | Relative L2, input 0 / 1 | Issued vectors, input 0 / 1 | Operator wins over post-F2 linear8 |
|---|---:|---:|---:|
| POT / POT | 0.019875 / 0.019544 | 192402 / 195175 | 0 / 48 |
| POT / linear | 0.016710 / 0.016750 | 193003 / 195849 | 7 / 48 |
| linear / POT | 0.017771 / 0.017278 | 202860 / 207165 | 15 / 48 |
| linear / linear | **0.014056 / 0.014027** | 203591 / 207966 | 28 / 48 |
| Existing post-F2 linear8 | 0.018390 / 0.017366 | 138240 / 138240, dense control | — |

The matched direct regional-code path issues 284778 vectors per input. The
linear/linear executor saves 28.509%/26.973% against that path, compared with
32.438%/31.464% for POT/POT. Against the stronger post-transform linear8
control it has lower pooled error but about 47–50% more matrix vectors, before
that control's optional zero skipping. The results establish a tradeoff rather
than an unconditional optimization. Post-F2 higher-precision source/weight
controls are required before attributing the quality gain to a better method.

Prepared weight digit-bank payloads total 119472128 bytes for POT weights and
120913920 bytes for linear weights across the sampled operators, versus
36864000 live direct weight-code bytes. These are aggregate payloads, not
simultaneous residency or compulsory transfers. Source scale changes do not
change these prepared weight banks. Bank admission, programming amortization,
source reuse, output state and vector-unit processing remain unpriced here.

## Independent numerical checks

Each of the three changed-encoding campaigns checks all 8847360 canonical
integer group values against dense direct integer convolution. A separate
implementation regenerates those values, 9043968 retired FP32 values and
384 quality records per campaign, as well as current transforms, digit masks,
matrix counts and bank payloads. The upgraded auditor also passes the original
POT/POT report without rewriting its historical arrays.

Integer equality does not imply floating equality across retirement graphs.
The three changed encodings have respectively 2690859, 2698670 and 2905395
values differing between group retirement and physical-partial FP32 execution.
Maximum absolute difference is 0.0009765625 in each campaign; pooled relative
differences are approximately 5.58e-8, 5.56e-8 and 6.36e-8. These differences
are much smaller than the measured quantization error, but are retained rather
than silently treated as bit identity. This is a declared ordinary FP32/64
reference, not validation of custom or analog arithmetic.

## Reproduction and retained data

The [capsule](statistics/2026-12-05-spatial-linear-controls/README.md) preserves
144 output containers, all reports, CSV tables and execution logs. Native
probes and independent audits used clean public source `88f6ac5a`; the pooled
summary used `9fabb93d`. The 39 focused quantization/execution/audit tests and
two summary tests pass. Maximum RSS was 734644 KiB for the probes and
846900 KiB for the audits. All jobs ran sequentially on CPU with two threads;
no new model downloads were needed. CPU time is not target-device time.

For each pair `pot linear`, `linear pot` and `linear linear`, run:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_spatial_digit_quality.py \
  --source results/spatial-winograd-digits-20261205/report.json \
  --modes none --source-encoding linear --weight-encoding linear \
  --output results/spatial-linear-linear-quality-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_spatial_digit_quality.py \
  --source results/spatial-linear-linear-quality-replay/report.json \
  --output results/spatial-linear-linear-quality-audit-replay
```

Use distinct output directories for each pair. The summary command accepts the
four corresponding independent `--audits` reports, including the POT/POT
regression audit, and writes its JSON and two CSV tables through
`scripts/report_spatial_scale_controls.py --output <new-directory>`.
