# Complete frozen-operator quality limits the initial digit-F2 candidate

Actual compacted digit execution now covers every captured output channel and
spatial position in the existing48 SANA/DC-AE operator samples. Across three
source-offset modes,26542080 integer group values agree with independent dense
FP64 direct convolution. A second implementation replays all8847360 canonical
integer values,9043968 retired FP32 values and384 quality records from the
saved arrays and original inputs. Bias and scale metadata are included.

Exact execution therefore works for the declared regional A8/W8 contract.
However, the original POT/POT quantizer is not yet a competitive quality/work
point against the existing post-transform F2 linear-scale control. Keep the
[earlier32% vector result](2026-12-05-spatial-winograd-digits.md) conditional on
its matched direct baseline; it is not an improvement over every Winograd path.

## Numerical and evaluation scope

Each6×6 region shares one current source POT scale per live C<=256 group.
Each output column shares one prepared weight POT scale over nine taps in that
group. The executor consumes those exact INT8 codes, performs every selected
low/high product, reconstructs/inverses in INT32, and uses identical-code direct
convolution for rejected rows. Source offsets change the implementation, not
the integer group result. All three modes match the previous work counters.

The saved canonical integer result is converted once to FP32 per channel group,
scaled by the exact source/weight POT product, and accumulated in ascending
group order; bias is added last. The separate physical-partial control starts
at FP32 zero, visits group-major packedK256 chunks, scales and accumulates each
partial in FP32, and adds bias last. The independent audit uses different
channel-major/tap-major full4×4 spatial lowerings and imports no producer
transform, execution or tile-assembly helper.

The original native FP64 convolution on the unmodified BF16-derived inputs and
weights is the quality reference. These are isolated frozen operators, not a
modified network trajectory or final generation/task-quality measurement.

## Accuracy versus existing controls

The following relativeL2 values pool squared output error/reference energy
across the24 sampled operators of each input. Complete per-operator and
per-region records are retained; this pooled quantity is not network accuracy.

| Computation | Input0 relativeL2 | Input1 relativeL2 |
|---|---:|---:|
| Regional source/weight POT8, exact digit/direct execution | 0.0198749 | 0.0195435 |
| Same codes, physical-partial FP32 control | 0.0198749 | 0.0195435 |
| Existing post-transform F2/POT8 | 0.0279499 | 0.0261735 |
| Existing post-transform F2/linear8 | **0.0183903** | **0.0173664** |
| Existing post-transform F4/POT8 | 0.0328135 | 0.0331663 |
| Existing post-transform F4/linear8 | 0.0222586 | 0.0216244 |
| Existing F2/BF16 transformed operands | 0.0018192 | 0.0016358 |
| Existing F4/BF16 transformed operands | 0.0027209 | 0.0028798 |

The regional candidate beats F2/POT in31 of48 operators, F4/POT in48 and
F4/linear in39. It beats F2/linear in **zero of48**. These controls have
different operand quantizers; their error cannot be inferred from equal labels
such as “eight-bit.”

The no-offset candidate issues192402/195175 sampled vectors, versus284778
for its matched direct path. The earlier post-transform F2/linear control
needs138240 dense vectors per input before any additional zero-row skipping.
Thus the current candidate also uses more matrix vectors than that stronger
control. This is unfavorable on the quality/matrix-work comparison; source
conversion, scale processing and physical storage costs remain separate
dimensions and cannot be invoked as unmeasured savings.

## Integer identity does not imply a universal FP32-prefix identity

All48 captured POT cases happen to have byte-identical integer-group and
physical-partial FP32 outputs:4521984 compared values. This empirical result
is weaker than an arithmetic equivalence theorem.

A [directed valid INT8 convolution](../tests/test_probe_spatial_digit_quality.py)
hasK256, source channels equal125 except channel0 equal1, five positive125
weight taps, one tap containing only the channel0 value1, and three negative125
taps. Each physical dot is exact; its FP32 prefix nevertheless crosses2²⁴.
The exact integer result7969001 becomes7969000 under that partial-sum graph.
The test demonstrates why reconstruction and retirement contracts stay explicit.
It is a constructed arithmetic example, not a measured model failure.

## Decision and next gate

Keep the current POT/POT variant as a verified reference rather than advancing
it directly into engine optimization. Next vary current source and prepared
weight scales between POT and ordinary linear scaling, separately. Common
scales across transform coordinates preserve the integer reconstruction
identity with either choice; their FP32 retirement and preparation costs still
need explicit controls. Higher-resolution codes can increase nonzero high
digits, so improved quality must be compared with newly executed vector counts.

Only a competitive point should proceed to finite source/weight/output memory
and weight-programming amortization, followed by complete-network quality and
other cached modern decoders. No offline activation calibration or learned
transform is required by this next control. No hardware-energy or novelty
conclusion follows from the present data.

## Reproduction and retained data

[Evidence capsule](statistics/2026-12-05-spatial-digit-quality) contains all48
actual NPZ containers, both reports and both logs. Canonical integer groups,
source/weight exponents, both full FP32 outputs and all region-error arrays
are preserved; unchanged parent data/model files are hash-referenced.
Public source revisions:90cf3269 for execution/quality and56f6f1a1 for the
independent audit. Twenty focused execution/quality/audit tests pass.
Peak RSS:731844KiB probe,730988KiB audit. Existing pinned NumPy2.5.4,
Torch2.11.0+cu128 and safetensors0.8.0 are used on CPU, without model downloads.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_spatial_digit_quality.py \
  --source results/spatial-winograd-digits-20261205/report.json \
  --output results/spatial-winograd-digit-quality-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_spatial_digit_quality.py \
  --source results/spatial-winograd-digit-quality-replay/report.json \
  --output results/spatial-winograd-digit-quality-audit-replay
```
