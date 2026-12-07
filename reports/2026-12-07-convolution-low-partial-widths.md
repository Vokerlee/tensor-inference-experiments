# INT16/INT24 frame selection is weak for the strong convolution control

Streaming inspection of six ordinary C512/O5123x3 SANA decoder sites on two
saved captures finds only932 of98,304 raw N128 LOW-product vectors fitting
signed INT16 under the strong local affine8/local-W8 control:0.9481%.
The earlier small transformer projection samples therefore cannot establish
that partial-vector INT16 storage will work equally well in these convolutions.

One-byte-per-frame INT16/INT24 selection saves only0.0556% versus fixed INT24
before scale metadata, encoder/decoder work or physical allocation. With each
tagged row independently aligned to64 bytes, it uses16.35% more bytes instead.
Do not promote this layout as a useful convolution optimization.

## Executed observation and numerical control

The existing partial inventory now accepts NumPy arrays without importing
Torch. Its old Torch-facing wrapper and histogram definitions remain available.
The receiver calls a read-only offline observer on each K256/N128 signed8 LOW
dot before HIGH correction, affine offset, scales or inverse. Observations
never choose precision or modify numerical outputs.

All eight [earlier factor controls](2026-12-07-common-k-factor-controls.md)
reproduce every prior output hash, work counter and metric. That comparison
covers12,582,912 output words. The receiver also retains independent FP64 checks
of its bounded integer products. Nineteen focused tests pass, including signed
boundary cases, metadata/alignment accounting, source factors and read-only
observation. No new full-network inference or independent inputs are used.

Peak RSS is97,868KiB with a200MiB/no-swap/one-CPU limit; no Torch, downloaded
models or stored intermediate tensor copies. All eight modes observe98,304
nonzero-source frames each. Reused products across retirement-only controls
are explicitly retained rather than counted as independent measurements.

## Widths depend on the numerical policy

| Source / weights | Frames fitting INT16 | Output SSE / local control |
|---|---:|---:|
| Local affine8 / local W8 |0.9481%|1.0000|
| Local affine8 / common W8 |2.0477%|1.0978|
| Common affine8 / common W8 |5.8797%|1.4301|
| Common symmetric8 / common W8 |40.9536%|2.4144|
| Common nested8/9-S4 LOW / common W8 |23.7701%|1.4952|

The nested row describes LOW products only, not its subsequently corrected
wide products. The largest narrow fraction belongs to a quantizer with much
worse receiving error. It cannot be selected as an equally accurate compression
scheme. Compression must preserve a fixed numerical policy, or compare the
joint quality/resource tradeoff explicitly.

For the local affine8 control, signed frame widths are16:932,17:24,238,
18:59,989,19:12,802 and20:343. The18-bit class contributes most frames; the full
vector is wide if even one component exceeds INT16. No source row has a common
nontrivial power-of-two factor, so the existing exact source-factor normalization
does not improve these widths. This is measured for these captured rows,
not an all-input convolution or transformer property.

## A fixed24 comparison changes the conclusion

The raw bounded K256 signed8×symmetric-W8 dot fits signed24 without needing a
runtime width observer. Fixed24 is therefore a stronger payload baseline than
FP32. For98,304128-lane vectors:

| Layout for the local affine8 control | Bytes |
|---|---:|
| Fixed FP32 array interface |50,331,648|
| Fixed INT24 payload,384B per vector |37,748,736|
| Adaptive INT16/INT24 payload alone |37,629,440|
| Adaptive payload plus one mode byte per vector |37,727,744|
| Independently64B-aligned tagged adaptive rows |43,920,896|

No layout here includes prepared weight scales, per-source scale/offset/context
delivery, buffer ports or codec service. A separate packed tag plane can change
alignment overhead, but its lookup/coalescing/allocation costs must then be paid.
The existing inventory's1B-tag layout is an explicit hypothesis, not a measured
transaction format for the target device.

All five distinct LOW encodings fit INT24. None of the eight controls beats
fixed24 under the independently aligned tagged-row layout; even commonSym8
uses3.02% more bytes. Its superior unaligned narrow fraction does not fix that
layout, and its worsened quantization error remains a separate disadvantage.

All sampled frames also fit signed20, but fixed20 is not guaranteed by the
K256 operand bound. Untested future inputs need an overflow/fallback contract.
It is a sample property, not evidence that a constant20-bit implementation is
universally exact or that another packing grid should be promoted immediately.

## Hardware scope and next use

The target's fixed128-FP32/512B-per-vector output is unchanged. Raw integer
packing requires a different port, ISA representation, receiving conversion or
an explicitly placed storage codec; payload bytes alone do not shrink those
transfers. The raw integer inventory cannot be applied directly to FP32 scaled
partials or recurrent feedback. Arbitrary per-lane weight scales also do not
fit the earlier single-POT-exponent codec without additional metadata/semantics.

Near-core accumulation that avoids a partial write/read remains a stronger
control. The remaining useful question is which partials actually need storage
or transport in a paid source/weight/result schedule. Neither the width
inventory nor an INT16/INT24 codec by itself establishes a new contribution.

The [capsule](statistics/2026-12-07-convolution-low-partial-widths/README.md)
retains all per-case histograms, exact-factor statistics, quality/work bindings,
source snapshots and logs. Preserve this unfavorable result and its revisit
conditions: a different justified lifetime/layout, broader actual operators,
and net benefit against fixed24 or accumulation without partial storage.
