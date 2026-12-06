# Sparse refinement quality depends on degree; service depends on bursts and state

Existing S1/S2/S4/S8 refinement rules now run inside three complete cropped
decoder comparisons. S4 reduces correction work substantially relative to S8,
but its fidelity relative to the stronger zero-point8 control changes with the
input. Conditional queue projections further show that a small average number
of corrections does not establish a nonblocking correction path. Neither these
threshold controls nor their subsystem projections establish a new algorithm,
whole-accelerator speed or energy savings.

## Complete numerical controls

The six ordinary C512 convolutions, cached BF16 decoder, prepared W8 banks,
direct FP32 input graph and early inverse are unchanged. Each of the 128 px pilot
and two 256 px conditions executes original, symmetric8, zero-point8 and four
adaptive degree limits. Only the degree limit changes between adaptive modes;
no activation calibration, fitted layer thresholds or additional receiving GEMM
chooses the precision. The actual reference still computes both A8/A9 encodings.

Original, symmetric8, zero-point8 and S8 outputs reproduce their corresponding
[previous controls](2026-12-07-post-controls.md) exactly. Verified repeated output
files are hardlinked rather than rewritten. Only compact degree/occupancy
streams are added; full source-activation copies are not retained.

| Policy | Condition0 PSNR,dB | Condition1 PSNR,dB | Correction steps,0 /1 | Extra W8-row reads,0 /1,B |
|---|---:|---:|---:|---:|
|Symmetric8|58.03324|50.22530|0 /0|0 /0|
|Zero-point8|58.78739|51.62167|Different center-vector path|Different sum-vector path|
|A9/S1|58.01181|50.93852|27508 /15068|3521024 /1928704|
|A9/S2|58.38054|51.09950|123940 /60988|15864320 /7806464|
|A9/S4|58.91441|51.37713|436544 /278544|55877632 /35653632|
|A9/S8|59.24447|52.13687|1385364 /1232504|177326592 /157760512|

Every non-original 256 px control issues 786432 array vectors. S4 uses 68.49%/77.40%
fewer correction steps than S8, with PSNR lower by 0.330/0.760 dB. It exceeds
zero-point8 by 0.127 dB on condition 0, but trails it by 0.245 dB on condition 1.
S1 slightly degrades condition 0 relative to symmetric8 while improving condition 1.
Fewer corrections or a locally finer source grid therefore do not by themselves
determine final decoder fidelity. These outputs do not isolate contraction,
cancellation or receiving-weight geometry as the cause.

The 128 px pilot has PSNR 57.75969/58.31739 dB for symmetric8/zero-point8 and
57.64766/58.23894/58.68460/58.88432 dB for S1/S2/S4/S8, with 196608 array vectors.
All cases use reused cropped development inputs. They are not unseen prompt,
FID or original-resolution generation quality. The component/request distinction
in the [diffusion scope study](2026-12-01-diffusion-decoder-scope.md) still applies:
a decoder finding must not be extrapolated to arbitrary denoising step counts,
complete-request compute fractions or energy.

## Audited compact row streams

Each source group retains selected HIGH degree in U8, candidate degree in U16
and binary LOW occupancy in U8. Candidate degree can equal 256 and must not wrap
to zero. Streams preserve layer, source-batch, group and tile-major row order;
the projection reconstructs panel/K/column/coordinate/window issue order.

An independent saved-evidence audit reconstructs the existing degree rule from
candidate counts, checks precision identities, both degree histograms, batch
locations and every selected/occupied-row total. It binds 1769472 source decisions,
3096576 saved output words and10616832 logical array rows. It does not independently
encode the source activations or execute the neural network again.

## Conditional finite correction service

Seven predeclared profiles vary queue capacity 8/32, correction time 2/4 ticks,
context gap 0/256 ticks and weight-bank lifetime. Array issue period is four ticks.
These are abstract service ratios, not CPU/GPU timings or measured target cycles.
The saved software-batch order is a valid observation stream, not a proof of an
optimal physical loop schedule. Actual frontend, vector width, bank ports,
matrix programming, common scale/inverse work and array pipeline timing remain
separate implementation questions.

The following subset uses 32 result records, one correction-vector step per
array period, zero context gaps and pinning of unfinished correction weights.
The ratio compares conditional completion time with ideal arrivals under that
same profile. It is not complete NPU slowdown.

| Policy | Steps/array vector,0 /1 | Conditional completion ratio,0 /1 |
|---|---:|---:|
|S1|0.03498 /0.01916|1.00000 /1.00000|
|S2|0.15760 /0.07755|1.00018 /1.00000|
|S4|0.55509 /0.35419|1.05231 /1.00716|
|S8|1.76158 /1.56721|2.01664 /1.77226|

S4's mean is below one, yet bursts can fill the finite queue. With only eight
records its ratios rise to 1.09812/1.02628. For S8, doubling correction throughput
with 32 records gives1.21794/1.09855 rather than automatically eliminating all
waiting. These findings are conditional on synchronized LOW availability and
correction launch. Launching HIGH corrections from the source before the actual
matrix output arrives can change join buffering and stalls. That stronger
pipeline control is unimplemented here and is required before using these
subsystem counts as physical hardware requirements.

Adding 256 gap ticks supplies 64 array periods of common context preparation.
It reduces the relative correction penalty, but does not make execution faster:
condition 0 S8/pin takes 6343792 ticks without gaps and 7754956 with them; the
corresponding ideal-arrival denominators are 3145728 and 6291200. Ratios with
different common preparation costs are not direct speedup comparisons.

## Result retention and argument-bank lifetime

All rows retire in original issue order. A zero-correction row can therefore
wait behind an unfinished corrected row; counting only sparse jobs misses its
result-holding demand. This ordered, stall-only projection changes neither
codes nor arithmetic association, so the existing numerical quality is reused.
It does not evaluate a controller that drops repairs or changes its decisions.

Each declared pending record holds 512 B LOW I32,4 B source scale,16 B position tags,
one count byte and up to two bytes per sparse entry, aligned to16 B. A 32-record
S4 queue reserves 17408 B; S8 reserves 17920 B. Those counts are additional to the
common receiver state, not proofs that the complete result schedule fits 2 MiB.

Sparse correction also needs the receiving W rows after the LOW product. The
pinning profile retains unfinished W contexts; the drain profile waits before
changing contexts. Observed pin profiles need up to two 33280 B code/scale banks;
drain profiles need one. At S4/32/zero-gap, draining raises conditional ratios
to 1.10511/1.03621 while releasing the old bank. Existing ARG cache storage can
satisfy some pins; it must not be counted again as a separate free cache. Source,
weight, metadata and other live state still share the 2 MiB argument arena.

## Preserved evidence and checks

The [capsule](statistics/2026-12-07-refinement-service/index.json) contains ten
complete reports, all compact row/final-output arrays, commands, summaries and
logs, with immutable hardlinks and content deduplication. No models or checkpoint
copies are added. Three complete seven-case probes and three independent audits
are terminal. All 84 conditional profiles cover 49545216 projected vector arrivals;
the independent tick-stepping oracle verifies the event model on 216 synthetic
random configurations plus explicit ordering, pinning and zero-work cases.

All 84 affected tests pass. Maximum NN RSS is 1445004 KiB under 1800 MiB/no-swap/two-CPU
limits; projection RSS is 67164 KiB under 1000 MiB. Those are host resources, not NPU
memory or runtime. Numerical source is public a5f93130 and projection source is
public c5228b7c; the subsequent source comments clarify dispatch timing without
changing the executed algorithms. Reproduce with `probe_cpu_sana_post_controls.py
--degree-limits 1 2 4 8 --record-rows`, `audit_cpu_sana_post_controls.py` and
`probe_refinement_service.py` using the archived bound commands.
