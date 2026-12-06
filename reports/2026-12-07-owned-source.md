# Writer-owned activations preserve decoder bits; source lifetime still limits capacity

The numerical decoder now passes INT8 producer codes and tagged16-bit scales
between an eligible pointwise writer and its convolution consumer. Nine complete
writer/consumer placement pairs preserve final bits, quality, logical work and
gathered source evidence exactly. A selected256px SiLU source retains2.03125MiB
instead of4MiB after its writer returns. This does not establish lower whole-graph
peak memory or energy: residual inputs and encoder/reader workspace remain live.

## Consumer graph and typed source contract

A configurable FX trace of the pinned residual block exposes two different uses.
Its input feeds conv1 and the final skip addition; its SiLU result feeds conv2.
The classifier requires a supported non-inplace pointwise writer, only supported
direct matrix consumers, full selected-consumer coverage and a single module call
site. Hooks, other consumers and incompatible uses prevent writer placement.
This covers FX-visible uses, not arbitrary aliasing or Python side effects.
[Graph capture and numeric rewriting](https://arxiv.org/abs/2112.08429) are established
infrastructure; the graph classifier is not a new general alias-analysis method.

The owned source stores only global I8 codes, I16 tags, shape and scalar original
input diagnostics. It retains neither the full BF16 writer output nor a global
I32 semantic-exponent plane. The reader gathers6x6 integer patches, inserts known
zero padding, decodes local exponents and invokes the existing fixed/dynamic
integer-Winograd receiver. It does not reconstruct the full BF16 input or
requantize overlapping windows. Raw consumers explicitly reject this type.

The existing approximation remains: source/weight quantization and selected
alignment still differ from the original BF16 model. Moving the same pixel128,
spatial1 quantizer adds no new approximation in the paired tests. Each gathered
pixel has the same channel group and values as before, including zero padding;
window extraction therefore preserves its codes and tags. This reasoning does
not cover a quantizer whose range depends on a different spatial window.

## Executed placement and route controls

Twenty-two complete small-decoder comparisons use the same two cached latent
conditions, with two128px pilot runs and twenty256px runs. Nine new placement
pairs compare writer output with a freshly recorded consumer control. Five
consumer repeats additionally reproduce earlier results; eight other controls
change the graph route and must be evaluated numerically.

The six selected ordinary C512 convolutions remain the only matrix interventions.
Two predeclared policies are fixed h1 and the current exponent-only observer with
one global1/32 additional-alignment tolerance. Each is tested with producer input
for all selected convolutions, only graph-eligible sources, or only shared sources.
For this supported residual block those correspond to both convolutions, conv2,
and conv1 respectively. The assignment follows graph uses rather than matching
layer-name substrings. The raw-A8 control remains unchanged.

| Policy and producer assignment | Condition0 vectors | PSNR,dB | Condition1 vectors | PSNR,dB |
|---|---:|---:|---:|---:|
|Raw post-transform A8|786432|58.03324|786432|50.22530|
|Fixed h1,all|1071516|57.75145|1110060|50.48349|
|Fixed h1,eligible only|1017804|57.54960|1027332|50.35850|
|Fixed h1,shared only|840528|57.39818|869064|50.07428|
|Exponent-only1/32,all|1144868|57.85943|1171328|50.53100|
|Exponent-only1/32,eligible only|1075492|57.72317|1052048|50.34921|
|Exponent-only1/32,shared only|855568|57.65301|906136|50.49807|

Writer and consumer placements have identical numerical entries within a row.
The128px fixed-h1 pair also preserves260932 vectors and57.53329dB. All original
CPU references and raw-control output bits match their corresponding records.

On condition1, shared-only exponent selection uses22.64% fewer vectors than its
all-producer counterpart, with PSNR lower by0.033dB. It also improves both partial
axes over fixed-h1/all. On condition0, raw A8 still dominates every producer
assignment in vector count and image MSE. All weak/opposite controls are retained.

The shared-only point has **no eligible writer-owned source**: its shared input
must remain BF16 for the skip path. Do not combine its vector reduction with the
payload reduction of a different route. The observed frontier concerns only
vectors and image MSE; frontend, source/weight reuse, observer and physical-memory
costs may change its ordering. These two reused conditions are not a task-quality,
FID or original-resolution generation evaluation.

## Retained payload and necessary capacity controls

At input shape1x512x64x64, one owned SiLU activation contains2097152 code bytes
and32768 tag bytes, totaling2129920 bytes. The original BF16 payload is4194304
bytes. Semantic I32 exponents exist only in the gathered reader patches. Unit
checks confirm the owned object does not keep its original BF16 tensor alive.

The coded source alone is2.03125MiB, already larger than a declared2MiB argument
arena before weights, im2col or other state. Omitting its small headers would
therefore give a false source-only fit. Padding can also make an owned format
larger: for C channels its current per-pixel allocation is130*ceil(C/128) bytes,
versus2*C for BF16. Valid graph ownership is not sufficient for profitable format
admission. The measured layers have C=512 with no channel-tail padding.

The original-size operator contract is256x256 with512 input/output channels.
Its one BF16 source is64MiB; corresponding owned code/tag payload is32.5MiB.
A retained BF16 skip input plus that SiLU source would occupy96.5MiB before any
weights or other tensors, exceeding a64MiB general-memory study budget. This is
a shape-only necessary-capacity check, not an original-size quality run. Tiling,
streaming, staging and stronger fusion controls remain mandatory.

The current Torch writer first computes a whole BF16 SiLU result, then encodes
it. Encoder scratch and overlap with other tensors may raise execution peak.
Its NCHW code/tag arrays also do not demonstrate a physical bank layout, packed
transaction count or a fused hardware writer. A streaming implementation and its
range-readiness buffer require a separate paid schedule. Local argument-memory
recoding can remain useful even when an original general-memory tensor is kept;
that is distinct from globally replacing its storage.

## Verification and implication

The affected pipeline/graph suites pass107 tests, with three additional ownership
audit tests. Twenty-two independent saved-output audits check12091392 output
words and32243712 logical rows. Twenty-two saved graph/ownership/equivalence
audits check27 owned layer records and1608 paired source-hash records. Ten
metadata audits replay86016 decisions, explicitly accounting for raw layers in
mixed routes. These audits do not independently run the network or source
encoder, prove arbitrary alias safety or measure physical peak memory.

The [evidence capsule](statistics/2026-12-07-owned-source/README.md) retains77
compressed reports and128 attachment references, with output arrays, graphs,
source records, weak cases and portable summary code. All archived Git payloads
are verified. Maximum RSS is1460364KiB within a1800M/no-swap/two-CPU scope; no
checkpoint is downloaded or copied. CPU duration is not target runtime.

This establishes a usable source-representation boundary for further experiments,
not a complete new energy optimization. The next comparison must price source
lifetime and finite memory together, while retaining the stronger existing
post-transform affine and adaptive higher-precision controls. Another source-only
byte reduction or tolerance sweep would not resolve those competing costs.
