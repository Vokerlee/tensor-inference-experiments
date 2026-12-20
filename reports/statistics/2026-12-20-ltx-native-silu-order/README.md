# A fixed-format control for native LTX SiLU retention

The [fixture replay](../2026-12-20-ltx-silu-order-format/README.md)
found a row capacity gain from choosing both format and retention
schedule against a declared bank of SiLU receivers. This experiment
holds its suffix-aware rule, format options, tolerance and the 32-tick
arrival profiles fixed. It replaces the fixtures with two native
decoder cuts and adds a static low-precision comparison.

## Recover the receiver from its original inputs

Use the [byte-checked convolution archive](../2026-12-02-ltx-native-convolution-captures/README.md).
At the first decoder mid-block, take the input convolution output,
then execute RMS normalization, affine modulation and SiLU. At the
second mid-block, first add the original input convolution output to
the first block's second convolution output with BF16 rounding.
Then execute the second block's RMS, affine and SiLU. The reference
values come independently from the centered source patches of the
following convolution. The two resolutions reuse one source clip.
The second graph cut adds a native residual predecessor without
expanding the media sample.

Reconstruct the timestep-zero embedding from the same pinned
checkpoint, using only the two embedding linear layers and the
first two scale-shift rows from each block. The LFS identity
matches the archive and each of the six bounded tensor ranges is
recorded. The [pinned checkpoint](https://huggingface.co/Lightricks/LTX-Video-0.9.7-dev/tree/2101082f5eb5540770a2df43747feadb6f69b889/vae)
supplies 18,894,848 bytes of tensor payload. No checkpoint is installed.
The BF16 receiver replay reproduces all 327,680 sampled output values.
The boundaries and modulation order come from the captured Diffusers
source. The [embedding implementation](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/embeddings.py)
and [RMS implementation](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/normalization.py)
specify the corresponding local operations.

Keep the exact original RMS statistic. As in the fixture, the
packing rule uses a prefix-energy bound, a signed SiLU derivative
envelope, and four abstract observation passes. The separate BF16
replay checks observed error against the native reference.
The frame and later decoder outputs are outside this comparison.
All reported service times are model ticks using resident
modulation and the shared bank and vector costs of the fixture.

## Compare adaptive and fixed formats

For the fixed format control, enumerate all 16,384 masks across
seven N128 panels, with the final panel always wide. Each fixed
mask receives the same schedule and byte accounting, with zero
format-selection observation passes. For its storage and numerical
criteria it uses the observed native output error. A mask picked
using 128-resolution rows transfers to the 256-resolution capture.
The per-capture best mask is an additional retrospective control.
Exact storage is independently optimized per row over its two modes.

## Results

At 32-byte alignment, 32 ticks between arrivals and a 1,536-byte
arena, the frozen adaptive decision improves feasibility over
every exact plan. The strongest static low-precision comparison
changes the conclusion.

| Resolution | Receiver input | Rows | Exact | Adaptive, four passes | Fixed format |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Convolution | 32 | 0 | 23 | 32 |
| 128 | Residual sum | 32 | 0 | 32 | 32 |
| 256 | Convolution | 128 | 0 | 125 | 128 |
| 256 | Residual sum | 128 | 0 | 128 | 128 |

The same mask wins in all four cohorts. It leaves the first and
last panels wide and stores the other six as E4M3. The adaptive
choices fit 308 rows and show no native post-SiLU RMS violation
of the 1/32 tolerance. The largest observed RMS is 0.01856 when
rounded upward to five decimal places. The fixed format fits all
320 rows at 390 ticks each. The 128-resolution selection covers
all 256 held 256-resolution rows without changing the mask.
Format coverage at these two resolutions gives no guarantee for
another clip or timestep. The retrospective fixed mask is
judged by measured error. A compiler that requires a guarantee
for every unseen row would still need a separate bound.

At 2,048 bytes and 32-byte alignment, exact fits all rows. The
adaptive rule saves one or two ticks on ten of 320 rows and ties
on the other 310. At 256-byte alignment it ties exact throughout.
At 1,536 bytes, doubling modeled observation work cuts adaptive
admissions from 308 to three. The native comparison supports a
capacity benefit from narrowing, and favors fixed E4M3 on these
captures. Testing online selection again would require a
variation in receivers or inputs that defeats the fixed mask at
matched quality and service.

## Reproduction

Run `python3 scripts/ltx_native_silu_order.py --output /tmp/ltx-native-silu.json`
using the repository NumPy pin. The [first successful native
replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50580234127)
and [exhaustive fixed-mask replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50580356418)
match all adaptive admission decisions, masks, timings and
reservations. The second generates [result.json](result.json)
at `snapshot/ltx-native-silu-order-20261220`.
