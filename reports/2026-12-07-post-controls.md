# Stronger dynamic post-transform controls improve complete decoder fidelity

Current-range zero-point8 and the existing sparse A9/S8 policy improve final
decoder fidelity over symmetric A8 on both reused 256 px conditions, with the same
786432 array vectors. Both also exceed all producer assignments in the preceding graph-route
comparison in image PSNR while issuing fewer array vectors. Their extra work differs:
affine8 compensates a center using prepared weight sums; A9/S8 performs sparse
weight-row corrections and executes two candidate encodings. This comparison
does not establish an energy ordering or a new quantization algorithm.

## Matched full-forward scope

The original BF16 decoder is loaded from the same cached, hash-bound checkpoint.
Only six ordinary C512-to-C512 padded 3x3 convolutions change. The remaining
decoder operations and the two reused cropped latent conditions are unchanged.
The 128 px pilot and two 256 px runs each execute fresh original, symmetric A8,
zero-point8 and adaptive A9/S8 forwards. Original outputs and raw-A8 output bits,
quality and layer work reproduce their corresponding historical controls.

Prepared post-transform W8 banks are identical across the three controls. Each
uses the same direct FP32 input-transform graph, K256/N128 integer dot contract,
source scale before weight scale, early FP32 column inverse, bias and BF16 layer
boundary. Integer modes are a proposed backend contract; their CPU execution
does not establish a native INT8 mode in the target accelerator.

Both added policies reuse existing encoders and control rules. They observe the
current transformed activation rows without activation calibration. Zero-point8
includes zero in the current range and forms `qW + c*sum(W)` before scaling.
Prepared symmetric W8 sums fit I16. Sparse A9/S8 selects the finer symmetric
encoding only when its radix256 HIGH degree is between one and eight; otherwise
it retains A8. One LOW array dot and paid scalar/vector corrections implement
the selected code. No extra receiving matrix multiplication chooses precision.

## Final quality and array work

PSNR uses the saved BF16-normalized/clipped images against the fresh original
decoder. It is not FID, original-resolution generation quality or unseen task
accuracy. Higher PSNR in these development cases does not establish a guarantee.

| Policy | Condition0 PSNR,dB | Condition1 PSNR,dB | Array vectors per256 px condition |
|---|---:|---:|---:|
|Symmetric post A8|58.03324|50.22530|786432|
|Current zero-point8|58.78739|51.62167|786432|
|Adaptive A9/S8|59.24447|52.13687|786432|

Raw-output relative L2 is 0.00298315/0.01248723 for symmetric A8,
0.00271362/0.01038545 for zero-point8 and0.00254811/0.00974144 for A9/S8.
The 128 px condition0 pilot has PSNR 57.75969/58.31739/58.88432 dB, respectively,
with196608 array vectors for each policy. All weak and unchanged controls remain
in the [evidence capsule](statistics/2026-12-07-post-controls/index.json).

For context, [the previous producer assignments](2026-12-07-owned-source.md)
range from 855568 to 1171328 vectors for the exponent-only policy at256 px, with
maximum PSNR 57.85943/50.53100 dB on conditions 0/1. Even the stronger zero-point8
baseline therefore improves both image fidelity and array count over all those
points. This is a partial numerical/work comparison. Producer-owned storage,
integer versus FP32 transforms, input traffic and correction service still
affect a physical comparison; the earlier storage/placement proof remains valid.

## Paid corrections, source encodings and metadata

| Additional obligation at256 px | Condition0 | Condition1 |
|---|---:|---:|
|Affine corrected128-component vectors|772060|770868|
|Affine padded correction components|98823680|98671104|
|Affine uncached I16-sum read bytes|197647360|197342208|
|Affine sum reads once per context **per software batch**, bytes|3145728|3145728|
|A9/S8 corrected128-component vectors|312872|245552|
|A9/S8 padded vector correction steps|1385364|1232504|
|A9/S8 extra W8-row read bytes|177326592|157760512|
|Affine actual encoded coefficient values|50331648|50331648|
|A9/S8 actual encoded coefficient values|100663296|100663296|
|Affine compact logical source headers, bytes|983040|983040|
|A9/S8 FP32 scales, bytes|786432|786432|
|A9/S8 sparse count/entry metadata, bytes|849118|739028|

The static padded affine-sum inventory is 32768 B per selected layer, 196608 B over
the six serial layers. This sum is not simultaneous peak residency. Holding or
reordering more contexts can reduce reloads relative to the software-batch
schedule, but requires paid local state and a compatible source/weight schedule.
Neither the repeated-read alternative nor the inventory alone is a physical
minimum access cost. Expanded FP32 sums, vector arithmetic and queue state cost
additional resources. A row with zero stored codes can still need its center
correction; array skipping cannot suppress that operation.

The adaptive reference actually computes both A8 and A9 encodings. Its lazy
fallback counts are retained as a distinct unexecuted alternative. Sparse W-row
read bytes are logical access demand at the correction interface, not assumed
off-chip traffic or measured SRAM transactions. Source headers are logical
payload; alignment and bank delivery can change their transfer size.

For a hypothetical correction unit serving one128-lane W-row operation per
cycle, sparse corrections alone demand 1.7616/1.5672 such operations per issued
array vector on the two conditions. This conditional average already exceeds
one; bursts, final merging, scales and bank conflicts are additional. A small
fraction of matrix MACs is therefore insufficient evidence of a cheap or
nonblocking correction path. No target lane count or clock is assumed measured.

The stated128-FP32-output interface implies 512 B per issued array vector,
irrespective of input precision. Its nominal total is 402653184 B for each added
256 px control. This is an interface ledger before possible downstream inverse
placement or compression, not a measured RESULT-memory write count.

## All-operator verification and preserved failed comparison

The batched receivers are checked on all 48 frozen operators, two policies each,
against the older encoders/integer correction executors and an explicit early
inverse. All 9043968 final FP32 words match exactly. This is independent dot and
inverse verification, not an independent source-quantizer or neural forward.

The first verification attempt stopped at operator 6. Its legacy matrix-based
input transform had a different FP32 association from the declared direct graph:
22476 source words and5039/4208 final words differed on that operator. Using the
same direct source graph eliminated both final differences. The successful probe
independently replays that graph in NumPy; it does not relax bit equality.
Across all 48 operators, the legacy source graph differs on 233189 words in 19
operators. This is an arithmetic-contract difference, not an INT8 receiver error.
The failed report, external failed state and log are retained without relabeling
the incomplete report as a successful48-operator run.

Three separate saved-array audits independently verify 1769472 output words and
5308416 logical array rows using NumPy BF16 rounding and complete source/work
coverage. They do not execute the neural network again or reconstruct hash-only
source codes. All 53 affected integration, ownership, graph, correction, audit and
adversarial FP32-transform tests pass. Maximum full-decoder RSS is 1400344 KiB;
the matched frozen-operator proof uses 990476 KiB, under explicit memory/no-swap
and two-CPU limits. No models or checkpoints were downloaded or copied.

Reproduce with `probe_cpu_sana_post_controls.py`,
`audit_cpu_sana_post_controls.py` and `probe_post_control_batch_receiver.py`.
The capsule retains all commands, reports, source hashes, output arrays,
conditional ledgers, failed predecessor and test logs. Executed decoder dev
commit 753dbd0c has the same source tree as public 2627cd52; audit and corrected
proof sources are public 8cd4b689 and 481b9eba. All timings are software execution
bookkeeping, never target accelerator timing or energy.
