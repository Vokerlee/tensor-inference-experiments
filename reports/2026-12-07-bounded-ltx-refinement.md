# Actual LTX weights expose a precision, correction and output-traffic frontier

The shared affine half-step policy improves pooled local FFN output error
64.26% against the previous two-DIV hybrid on six predeclared projections.
A stronger uniform affine9 baseline improves error further, while requiring
more HIGH array vectors and egress. Attention-output projections show a
less favorable adaptive tradeoff. This identifies competing useful points,
not a universal winning policy or a proven hardware energy saving.

## Fixed data, weights and arithmetic

Twelve calls use blocks0/23/47, self-attention-output and last-FFN projections,
and denoising steps0/49 from the existing byte-repeated nine-frame256px LTX
trajectory. Each contains four sampled rows. All source/scale/center identities
for the original three source policies match the earlier portability study.
No layer thresholds are fitted; degree4 remains global and predeclared.

Six complete native BF16 weight tensors are read sequentially in N128 row
blocks. Their FP32-value hashes exactly match the old full-weight evidence.
The largest read is4MiB raw BF16/8MiB FP32. That is host offline preparation,
not a2MiB ARG allocation. Full shards and a transformer are never loaded.
Both runs read503,365,632 checkpoint bytes including biases; that host I/O
count is not target inference traffic. Prepared W8 uses containing FP32
max/127 scales per output channel and K256 group for every source policy.

A historical capture report and refreshed report have different provenance
hashes. The archived original payload matches its old hash; current repository,
revision, settings, checkpoint identities, weights, calls and repeated native
outputs all match. These data equalities are checked explicitly. The initial
attempt rejected the report-hash difference before any output was created;
its log/state remain visible rather than weakening the provenance check.

For each N128 panel, K256 groups accumulate in ascending order. Integer LOW,
HIGH and zero-point corrections merge before FP32 source scaling, FP32 weight
scaling, FP32 K-group summation and FP32 bias addition. A grouped local quantized
result is compared with FP64 native-source/native-weight multiplication plus
bias. BF16 storage and the original GPU output are separate comparisons.
All additional comparator/oracle products are offline validation work.
No receiving GEMM selects a runtime precision.

## Why nominal bit widths are insufficient

For a nonzero current row, let l=min(0,min x), u=max(0,max x), and
m=max(abs(l),u). Before FP32 rounding, affine8 has step (u-l)/255 and
symmetric9 has step m/255. Their grid-resolution ratio is (u-l)/m, between1
and2. For a one-sided range it is1: a symmetric9 label need not improve
resolution over affine8. The shared policy instead obtains step S/2 from its
current affine8 step S. The uniform affine9 comparator uses span/511.
These are established grid properties, not a novelty claim.

Six actual controls are compared:

- Signed affine8 and arithmetic-equivalent U8 affine8, with actual zero-point correction.
- The original affine8/symmetric9 degree4 hybrid with two source encodings.
- The shared one-normalization affine8/half-step degree4 policy, HIGH up to±2.
- Uniform symmetric9 with sparse correction or a second HIGH array vector.
- Uniform affine9 with U8 LOW, binary HIGH and live zero-point correction, which may coexist with HIGH.

Integer signed/unsigned core modes remain hardware proposals. A signed lowering
of the unsigned LOW identity can move128 into the correction center; its actual
cost must be recomputed rather than assuming unsigned support or free offsets.
All six use the same fixed W8 grid. Uniform controls are strong established
baselines, not claimed new algorithms.

## Paired local error and paid work

Numbers pool six calls within each role, not the whole generator. Error is
squared pre-store output discrepancy to the FP64 native-weight reference.
Every row/individual case and separate gate/BF16/native comparison is archived.

| Role / policy | Output SSE | HIGH array vectors | Sparse128-lane steps | Offset vectors |
|---|---:|---:|---:|---:|
| Attention affine8 |222.548584|0|0|12,160|
| Attention U8 affine8 |222.548584|0|0|12,288|
| Attention old hybrid |212.903039|0|3,616|10,880|
| Attention shared half-step |214.577393|0|1,376|11,680|
| Attention uniform symmetric9 |142.996378|11,008|3,616|0|
| Attention uniform affine9 |135.313292|12,032|544|12,288|
| FFN affine8 / U8 affine8 |116.339033|0|0|49,152|
| FFN old hybrid |96.903562|0|72,032|15,200|
| FFN shared half-step |34.631184|0|47,072|29,632|
| FFN uniform symmetric9 |96.619680|15,200|72,032|0|
| FFN uniform affine9 |24.884862|18,208|67,264|49,152|

LOW vectors remain12,288 attention and49,152 FFN for every control. Shared
half-step array egress is6,291,456/25,165,824 bytes, attention/FFN. Uniform
affine9 increases these to12,451,840/34,488,320 bytes through additional HIGH
vectors. These are fixed128-FP32-scalar interface demands, not SRAM writes,
measured energy or a native wider-core comparison. A native9 core is another
hardware comparator with its own area/ports. HIGH-zero lanes do not remove
all partial-sum forwarding costs of a HIGH vector.

The shared FFN policy uses fewer sparse steps than the old hybrid but more
offsets; one individual FFN comparison worsens3.74%. Attention pooled error
worsens0.79% versus the old hybrid. Uniform affine9 improves FFN error another
28.14% relative to shared half-step, while paying dense HIGH and more sparse/
offset work. Thus sparse steps alone do not rank total cost. SUMW coefficients
can be cheaper than arbitrary multiplication; cached weight sums, correction
lanes, gathers and live source work need explicit prices. U8 affine8 reproduces
all signed affine8 integer/scale/final bits, but does not reduce FFN offset
counts: the actual negative tail keeps its zero point nonzero.

The four source rows are a partial sample, not the full matrix M dimension.
Their correction counts cannot establish whole-call traffic, utilization or
steady-state hardware throughput. A full N128/K256 weight bank is resident
within a context; prepared weight loading and reuse require a declared full
schedule. No CPU timing is interpreted as accelerator time.

## Numerical boundaries and verification

FP64-reference values rounded through FP32 to BF16 match194,961/196,608 native
GPU output words,99.16%. They are not assumed bit-equivalent reductions.
Raw FP32-versus-FP64 SSE is about2.16e-7 attention and5.55e-8 FFN. Reference
BF16-store versus native SSE is0.19648/4.79654. Shared FFN stored-output SSE
versus native is41.3804, versus107.9601 for the old hybrid. These distinguish
reference arithmetic, storage rounding and the quantization effect.

Fixed-gate-weighted FFN SSE is26.5867 shared versus55.4405 old. This weights
local differences by captured gates; it does not simulate subsequent layers
or prove final video quality. The primary reference includes both activation
and fixed-W8 weight errors, which may reinforce or cancel. An activation-only
reference using the same decoded W8 weights is a required next factor control
before attributing all output gains to intrinsic activation fidelity.

The paired run at clean public source
`4017a9f929d68e6ebca53a813ad0882878ec06b1` reproduces every complete record of
the original five cases at `d873aded884001888b4af7344187096605b64781`.
Independent direct source queries and dense integer products reproduce all
1,179,648 output words and47,185,920 integer words/product chains. Weight hashes,
raw reference bits, BF16 diagnostics and bank-derived event counts verify.
The auditor imports no producer encoder, selector, sparse product or metric.
Four deliberately corrupted source records are rejected;27 focused tests pass.

Numeric runs peak at103,560/110,696KiB reported RSS under200MiB/no swap/one CPU
with a live2.5GiB Windows-headroom guard. The first audit reports anomalous RSS
without an original VmHWM/cgroup peak; its cause is not established. A repeat
instrumented independently observes96,260KiB VmHWM and a200MiB cgroup peak
including cache, with zero OOM events. Both records and a failed initial
profiling-wrapper log are retained. The [immutable capsule](statistics/2026-12-07-bounded-ltx-refinement/README.md)
preserves five reports and57 source/test/log attachments without tensor copies.

This completes a real-weight local gate and a stronger baseline comparison.
It does not establish a novel practical system or justify a whole-network
energy claim. Next separate activation/weight error interactions, then test
whether one shared normalization with a representation-aware bounded HIGH
path can improve this measured quality/work frontier. Full-model trajectories
and characterized hardware services remain necessary.
