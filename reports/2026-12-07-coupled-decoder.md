# Range/carry selection reaches the complete decoder, with a paid offset cost

The existing hybrid policy now runs through complete cropped SANA DC-AE decoder
forwards. Its S4 variant preserves more image fidelity than zero-point8 on both
256 px development conditions, while using substantially fewer sparse repairs
than the earlier symmetric9/S8 policy. This is a useful candidate comparison,
not an established energy win or a new quantization principle.

## Matched numerical comparison

The source is the current post-F2 FP32 activation row over K256. The unchanged
selector chooses symmetric9 when the coarse zero-point8 step is at least the
specified gain times its fine step, and its balanced-radix256 HIGH degree is
between one and the specified limit. Other rows retain zero-point8. Gain1
admits every nonzero source row in these observations; the S4/S8 degree limits,
not that range gate, make its selection. No per-layer activation calibration,
future output or additional receiving GEMM chooses a mode.

One actual signed-I8 LOW matrix dot is used per active receiver vector. Sparse
HIGH terms and the coarse center times prepared weight-column sums combine in
I32 **before** a single FP32 conversion. Source scaling precedes weight scaling;
ordered accumulation and the existing early inverse remain. Unit cases check
these partial products against the old integer oracle, including a zero LOW
row whose nonzero offset still needs work. This proposes an integrated integer
retirement path; native INT8/K256 support is not assumed to exist.

Each probe runs seven cases. Original, symmetric8, zero-point8 and old S8 outputs
are actually replayed and match their prior saved identities and quality.
Weights, six selected C512 ordinary3×3 layers, remaining BF16 decoder operations,
input crops and final image comparison are held fixed. No new prompt or1024 px
generation is evaluated;128 px is a pilot, not a third independent condition.

| Policy | Image PSNR, condition0 /1 (dB) | Sparse128-component steps, condition0 /1 | Offset128-component vectors, condition0 /1 |
|---|---:|---:|---:|
| Symmetric8 | 58.033 /50.225 | 0 /0 | 0 /0 |
| Zero-point8 | 58.787 /51.622 | 0 /0 | 772060 /770868 |
| Symmetric9/S8 | 59.244 /52.137 | 1385364 /1232504 | 0 /0 |
| Coupled S4, gain1 | 59.110 /52.326 | 436652 /278424 | 607216 /671420 |
| Coupled S8, gain1 | 59.367 /52.612 | 1385948 /1232192 | 460632 /526452 |
| Coupled S8, gain1.5 | 59.148 /52.423 | 1099940 /1009512 | 562388 /592088 |

Every non-original case issues786432 LOW array vectors per256 px probe; no HIGH
matrix pass is executed. Higher PSNR means closer to the same BF16 reference,
not necessarily better perceptual quality or learned-task accuracy.

The S4 hybrid saves68.48%/77.41% of S8 sparse steps. Its sparse RHS-row reads
fall from177326592/157760512 B to55891456/35638272 B in the declared uncached
row route. S4 beats zero-point8 by0.322/0.704 dB and old fixed S4 by0.195/0.949 dB;
it trails old S8 by0.135 dB on condition0 and exceeds it by0.189 dB on condition1.
The nonmonotone ordering does not establish error cancellation or contraction.

S8/gain1 adds many offset corrections with essentially unchanged sparse work.
On condition0 it actually uses584 more sparse steps than old S8. Its modest
quality improvement therefore has a clear extra cost. Gain1.5 saves20.60%/18.09%
of sparse steps but also adds offsets. Neither it nor S8/gain1 dominates S4
across quality and separate work obligations. Preserve all policies rather than
choosing one after observing a favorable input.

## Offset service and frontend obligations

Offset correction multiplies an integer center by an I16 weight-column sum;
a HIGH correction shifts/sign-adds a W8 row. These are different operations.
The S4 offset workload is0.772/0.854 vectors per LOW array vector, in addition
to0.555/0.354 sparse steps. There is no demonstrated spare VCU pipeline for it.
The previous S4-only queue results cannot be reused as timings for this hybrid.

Prepared sum inventory peaks at32768 B per selected convolution. The strong
once-per-context sum-read ledger is3138560/3145728 B for S4, versus
155447296/171883520 B if every offset vector reloads its padded sum. Caching or
broadcasting the sum therefore matters. Neither route is free, and its bank,
retention, multicast, ports and multiplication service must fit the shared
argument/result memory contracts along with ordinary weight/source traffic.

Even a simplified correction-only comparison is conditional. If one offset
vector costs alpha times a sparse correction step, the S4 hybrid beats old S8
only for alpha below1.5624/1.4210 on these inputs. Extra frontend, prepared sums,
state and ports tighten that condition. S8/gain1 has no positive such allowance
on condition0. These ratios are component sensitivity bounds, not measured
energy or a claim that the operations have equal cost.

The implementation actually encodes both candidates:100663296 value visits per
256 px case. A projected lazy fine-first schedule for S4 would use90097152/
94299904 visits, including39765504/43968256 failed-trial visits beyond a single
encoding. This is not a cheap implemented controller. Logical source headers
cost1179648 B; HIGH entry payload adds218326/139212 B for S4. Aligned words,
metadata ports, trial/source buffering and quantization arithmetic remain.

## Evidence and research decision

The [immutable capsule](statistics/2026-12-07-coupled-decoder/README.md) contains
all final arrays, ordered typed row observations, reports, weak policies,
resource logs, commands and aggregate component counts. Independent auditors
reconstruct current gain/degree decisions, selected centers/steps, static
weight-sum masks, exact work ledgers and saved final-output quality. They check
3096576 output words,10616832 logical receiver rows and1769472 source-trace rows.
Seventy affected tests pass. They do not independently rerun every network op.

This closes the missing complete-decoder check for the old hybrid. It supports
retaining S4/gain1 for a paid offset/sparse implementation comparison, rather
than promoting all hybrid variants or another range-threshold sweep. The
broader research still needs a useful executable controller with bounded
frontend/state service, stronger model/input coverage and a defensible novelty
boundary against existing dynamic outlier and affine quantization hardware.

## Selected-layer scope against the existing full request

The [bound shape calculation](statistics/2026-12-07-coupled-scope.json) selects
these same six layers from the existing independently dispatch-checked complete
[denoiser/decoder profiles](2026-12-01-diffusion-decoder-scope.md). Their direct
convolution MAC count is57982058496 at256 px and927712935936 at1024 px, exactly
sum(B * N * H * W * C *9) over the six layers. Both represent22.1713% of decoder
matrix/convolution MACs. In the two-step, one-branch arithmetic scenario this
is15.4340%/17.4849% of the modeled denoiser-plus-decoder MAC denominator.

These are scope bounds from existing shapes, not measured energy fractions.
The denominator excludes encoder, scheduler and vector work. The1024 profile
does not validate1024 numerical quality. A percentage reduction in HIGH
corrections is a fraction of a component inside these six operators, so it
cannot be reported as a comparable percentage of total request energy. Broader
operator/model coverage and component costs remain necessary research gates.
