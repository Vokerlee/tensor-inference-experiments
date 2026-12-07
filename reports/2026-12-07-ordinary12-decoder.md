# The current-range hybrid survives broader ordinary-convolution coverage

The existing S4/gain1 zero-point8/symmetric9 hybrid now changes12 ordinary
SANA DC-AE convolutions rather than six. It improves both raw output MSE and
image PSNR over symmetric8 and zero-point8 on both256 px development inputs.
It requires72.41%/78.29% fewer sparse correction steps than symmetric9/S8,
but adds roughly1.27M/1.35M offset vectors and retains both source encoders.
This is a broader numerical candidate, not an established energy improvement.

## Scope and actual execution

Selection uses bound operator contracts: all16 F2 coordinates active,
C a positive multiple of256 and N a multiple of128. Runtime dimensions
follow the declared crop. No activation statistics, labels or layer-specific
quality fitting select the scope. Six C512 and six C256 convolutions qualify.
The original six-layer default is retained and its seven128 px outputs match
previous control identities. Changed scopes execute fresh symmetric8 controls;
the old six-layer raw output is not treated as a12-layer baseline.

The complete cropped decoder runs for every case, with each selected source
actually quantized and every subsequent layer consuming the changed result.
The policies are original, symmetric8, zero-point8, S4, S8 and the existing
S4/gain1 hybrid. Current ranges select scales; no extra receiving GEMM selects
precision. The128 px pilot and two prior256 px conditions are development
inputs, not new generation trajectories or population quality evaluation.

These12 operators cover44.3425% of the existing decoder's dense MAC count,
versus22.1713% for the six C512 operators. Their shares of the modeled two-step,
one-branch denoiser-plus-decoder request are30.8681% at256 px and34.9698% at1024 px.
The capsule binds both original denominator profiles and the calculation.
These are derived MAC shares, not energy shares or1024 numerical results.

## Fresh output quality and work

Image PSNR compares existing BF16 scale/shift/clamp outputs with the original
decoder. Raw FP32 output MSE is preserved separately; image observation can
change the ordering of close results.

| Policy | PSNR, condition0 /1 (dB) | Raw MSE, condition0 /1 | Sparse128-component steps, condition0 /1 |
|---|---:|---:|---:|
| Symmetric8 | 56.727 /48.864 | 6.673e-6 /4.699e-5 | 0 /0 |
| Zero-point8 | 57.479 /50.199 | 5.532e-6 /3.318e-5 | 0 /0 |
| Symmetric9/S4 | 57.507 /49.990 | 5.497e-6 /3.530e-5 | 749066 /539330 |
| Symmetric9/S8 | 58.018 /50.935 | 4.800e-6 /2.765e-5 | 2714408 /2479958 |
| Hybrid S4/gain1 | 57.729 /50.912 | 5.164e-6 /2.755e-5 | 748924 /538290 |

Every non-original case issues1572864 LOW array vectors. No HIGH matrix pass
executes; sparse repairs use weight-row vector corrections. The hybrid loses
0.289/0.023 dB relative to S8, while its condition1 raw MSE is slightly lower.
The hybrid's benefit over zero-point8 is0.251/0.714 dB. A scalar ranking does
not prove where errors cancel, nor establish perceptual accuracy or FID.

## Costs that the sparse count leaves out

The hybrid performs1269854/1354826 offset corrections in addition to its
sparse steps. An offset multiplies a center by prepared column sums; one
sparse step shift/sign-adds a weight row. Their costs differ. Prepared sums
occupy32768 B per C512 layer and8192 B per C256 layer. The declared
once-per-context cache control reads6284288/6290944 B; uncached reads are
325082624/346835456 B. Sparse W-row reads are95862272/68901120 B.
Zero-point8 also pays offset work; the summary retains its separate counters.

Ignoring every other difference, the hybrid's correction work beats S8 only
if an offset costs less than1.5478/1.4331 sparse-step units on the respective
inputs. This linear discriminator excludes encoders, source retention, ports,
scale/inverse work, setup, overlap and quality matching. It is not a hardware
latency or energy estimate. Earlier symmetric S4 queue models omit offsets
and cannot be reused as timings for this hybrid.

The broader scope doubles LOW vectors but triples source values per encoding:
150994944 at256 px, versus50331648 in the old six-layer scope. C256 layers
have larger spatial maps and two output panels rather than four. Each prepared
source value is therefore reused less across N. The executable reference
performs301989888 encoding-value visits for the hybrid and S4/S8, including
both source encodings. This makes frontend efficiency more important as scope
broadens. These are implementation counts, not measured converter energy.

Logical metadata also differs between controls; it is not aligned SRAM traffic.
The original BF16 source is still retained upstream of post-transform coding.
Neither a smaller LOW operand nor fewer repairs automatically halves GENERAL
traffic. C128 short reductions and nearest-upsample operators remain outside
this scope; the latter require the existing virtual-source raw comparator.

## Evidence and implication

All outputs, compact row traces, weak controls, commands, resource logs and
independent audits are in the [immutable capsule](statistics/2026-12-07-ordinary12-decoder/README.md).
Four audits pass, including the default-scope regression and independent
contract/crop selection. Sixty-nine affected tests cover asymmetric C/N,
actual receiving convolutions, source decisions and false panel counts.

The quality improvement over simpler8-bit controls survives a meaningful
increase in operator coverage. The remaining discriminator is a cheaper
frontend and paid offset/sparse execution, followed by new inputs and broader
models. Plain binary scales, residual quantization and hardware-selected
microexponents are established prior art; they are controls, not novelty by
themselves. Native INT8 target support remains proposed. No chip timing,
whole-network energy or standalone PhD contribution is established here.
