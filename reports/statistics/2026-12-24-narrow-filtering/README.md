# Exact digit products and the cost of the filter path

The [window comparison](../2026-12-24-window-code-transform/README.md)
showed how input range can add issues even when the arithmetic product
count is optimal. Test a uniform, full-range integer contract, including
the other operand. Separate an arithmetic check from a transfer of the
model to [LTX shapes](../2026-12-02-ltx-native-convolution-captures/README.md).
No captured weights, image statistics or output quality are used here.

## Arithmetic and prediction

Use two output sites and three taps per axis. The input and filter
coefficients are independent integers in [−127,127]. A shared physical
scale per source tile and a scale per output filter may be applied
afterward. The [implementation](../../../scripts/narrow_filtering.py)
uses signed F(2,3) input sums and differences. The one-dimensional
prepared weights are w0, w0+w1+w2, w0−w1+w2 and w2. A staged inverse
restores the endpoint factors and divides by two exactly per axis.

At minimum rank, all activation forms require more than one signed
eight-bit digit over the full domain. Of the 4^d filter forms, all but
at most 2^d require multiple digits. Price each product separately.
Split a wide operand into a centered low digit and a high digit in
radix 64. Use two dots for a single split and three for a double
split, multiplying both low parts, both high parts and the sums.
The expected signed eight-bit counts are 3×4^d−2^d.

| Axes | Direct dots | Wide products | Narrow dot issues |
|---|---:|---:|---:|
| 1 | 6 | 4 | 10 |
| 2 | 36 | 16 | 44 |
| 3 | 216 | 64 | 184 |

The [checker](../../../scripts/check_narrow_filtering.py) compares
all outputs against direct integer correlation for 48 synthetic
channel reductions, including constant extrema, mixed signs and
seeded full-range inputs, across the three dimensions and four
port modes. The counts matched, every digit dot reconstructed its
target, and the staged divisions were exact. The checks test the
construction. They do not prove a lower bound for all algorithms.

## Transfer to geometry

The two hash-checked manifests describe 45 calls each on the same
clip at two resolutions. Retain the complete pairs of output frames.
Both paths leave an odd last frame to the same external implementation.
The parent provides temporal context. Spatial padding is zero.
No numerical output of LTX was recomputed.

The proposed engine accepts 256 activation bytes and emits 128 signed
integer results per issue. A wide activation or weight occupies two
bytes, regardless of the exact 11 or 13 useful bits. A narrow one
occupies one. Weight programming is serialized and charged by bytes,
at p frames per 32768 bytes. All prepared panels are programmed once
per reduction and output group across all complete tiles of a call.
This assumption requires storage or streaming for the full reuse
distance. For each of the 64 coordinates the same prepared weight
can serve both activation digits. A double split has three prepared
weight versions. The four modes are alternative hardware contracts.

| Wide side | Channels per issue | Dots per group and tile | Weight panels per group | Input vector operations | Output vector operations |
|---|---:|---:|---:|---:|---:|
| Neither | 256 | 184 | 176 | 248 | 232 |
| Weights | 256 | 128 | 64 | 192 | 176 |
| Activations | 128 | 120 | 120 | 192 | 168 |
| Both | 128 | 64 | 64 | 192 | 112 |

The input path uses 192 additions for three separable axes plus
56 digit sums on the double-split path. The output path uses 112
inverse updates plus one weighted update per dot beyond 64. This
is a specified implementation with fused weighted accumulation,
free digit extraction and exact halving. The vector screen allows
one vector operation per frame on each of two independent paths.
It takes the maximum of the matrix plus programming demand and the
two vector demands, per reduction and output group. It allows full
overlap. Reuse across output groups or combining several reductions
before the inverse changes the screen.

The direct comparator packs consecutive taps in rows of 256
channels or aligns each tap to that width, then selects the cheaper
whole-call plan. It skips packets lying entirely in spatial padding
and pays no address-generation or accumulator overhead. A wide
alternative is compared with this ordinary eight-bit path.

| Clip side | p | Narrow | Wide weights | Wide activations | Both wide |
|---|---:|---:|---:|---:|---:|
| 128 | 0 | 11 / 0 | 33 / 11 | 0 / 0 | 45 / 0 |
| 128 | 128 | 0 / 0 | 0 / 0 | 0 / 0 | 11 / 0 |
| 256 | 0 | 22 / 0 | 33 / 22 | 0 / 0 | 45 / 0 |
| 256 | 128 | 0 / 0 | 11 / 11 | 0 / 0 | 22 / 0 |

Each entry counts calls below the direct cost before / after the
vector screen. The 11 survivors at p=128 have 256 input channels
and 5×32×32 outputs per channel. Per 128 outputs and four complete
frames the direct path costs 106032 issues plus 3456 programming
frames. The wide-weight route needs 65536 issues plus 16384 frames
of programming. The vector bound raises its floor to 98304 against
109488 direct. This gap is a budget for a schedule, not a speedup.

## Interpretation and limits

The cold cost alone can reverse the narrow calculation. Wide weights
can reduce total programmed bytes relative to three stored digit
products. Preparing digits on chip, retaining weights, preloading,
using BFP or a nonuniform panel schedule are different controls.
Equal area is not assumed. Registers, local and backing-store ports,
finite FIFOs, producer dependencies, scale estimation, crossing group
boundaries, array fill and drain, and actual critical paths are not
validated by the load totals. In particular a floating-point return
cannot be assumed to transport every raw integer dot exactly.

The [complete evidence](result.json) stores arithmetic checks and
shape classes. Each mode row gives serialized matrix work, issues,
weight volume in 32 KiB units and the vector screen, per output group.
The aggregate best chooses freely among interfaces and is only an
optimistic comparison. The first 128 and 256 labels describe clip
resolution, not matrix dimensions.

## Reproduce

[Code revision](https://github.com/Vokerlee/tensor-inference-experiments/commit/462b476dd9a29f13fb73ac6f2840e7e6b53b8b28) ·
[CPU workflow](../../../.github/workflows/narrow-filtering.yml) ·
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51490150479).
Only the Python standard library and the two archived manifests are required.

    python3 -B scripts/check_narrow_filtering.py --output result.json
