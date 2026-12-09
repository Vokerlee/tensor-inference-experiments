# Where late convolution quantization needs additional source information

Late window-specific scales have a concrete spatial dependency on only part
of the tested convolution geometry. An eleven-bit BF16 carrier reproduces
their codes; early INT8 followed by requantization changes some codes. Keeping
early INT8's own scales has lower aggregate source error but requires different
partial-product scaling. These are three different numerical/backend contracts.

## Question and matched controls

The probe uses tap-major 3x3 implicit convolution, proposed K256 integer groups,
and source atoms confined to one pixel. Atom width is `gcd(C, 256)`, where `C`
is the input channel count. Every receiver group contains complete source atoms;
its maximum can be recovered from their two-byte BF16 headers. Actual K tails
are retained without storage padding. Spatial padding is absent within the
sixteen valid windows of each preserved 6x6 patch; separate complete-layer
geometry accounts for 3x3/s1/p1 borders exactly.

The late reference computes the current maximum, FP32 division by 127, FP32
source division, nearest-even rounding and symmetric clamp. The packed carrier
retains its previously defined eleven-bit word window before gathering. Early
INT8 uses each source atom's own current scale. One control retains those scales;
another rounds its reconstructed values again to the late window scale.
The latter comparison isolates the additional rounding; it is not MicroQonv.

[MicroQonv](https://arxiv.org/html/2609.28358v1), Sections III-B/IV-B, already
changes source grouping to quantize before expansion. Its local scales still
need application along the dot product. This probe does not reproduce its
square NVFP4 recipe, training or reported memory gains. A grouping difference
alone proves neither novelty nor better task accuracy.

## Geometry makes part of the late decision unnecessary

When `C` is a multiple of 256, each tap-major K256 group lies in one source
pixel. Its current minmax quantizer can be fused before storage once that
channel group is available. An artificial later scheduling decision does not
justify a larger carrier. With `C=128`, most groups instead combine two taps;
with `C=32`, the first group combines eight taps and the actual tail one.

The two captures repeat the same 24 complete-layer shapes; count them once.
For a direct K256/N128 execution, 25,124,888 of 115,228,672 issued vectors,
approximately 21.8%, contain at least two nonpadding source pixels. They cover
823,281,942,528 of 3,660,423,233,536 nonpadding scalar products, approximately
22.5%. Six C128 layers dominate this context-dependent scope. These are direct
convolution geometry shares, not Winograd shares or whole-model energy shares.

## Actual saved-source comparisons

The two source sets contain 10,063,872 sampled values. Sixteen overlapping
windows per patch produce 40,255,488 scalar queries across 159,232 groups.
The carrier changes zero late codes. Early INT8 followed by the late quantizer
changes 140,917 codes, approximately 0.35% of those repeated scalar queries.
These are saved-source results, not full-model failure rates.

| Source reconstruction | Summed squared error |
|---|---:|
| Late reference / carrier query | 12,738,874.58 |
| Early INT8 with its own scales | 12,491,271.78 |
| Early INT8 requantized to late scales | 14,330,241.89 |

Early independently scaled values have about 1.94% lower aggregate source SSE;
requantizing them increases SSE about 12.5% relative to the late reference.
Source SSE is neither receiving-product error nor task quality. Preserving the
chosen late policy is therefore a capability, not a demonstrated quality win.

Early independent scales produce 174,087 contiguous scale runs across the
159,232 groups. These runs describe a straightforward partial-dot partition,
not an instruction lower bound: scale sharing, zero work, regrouping and a
native multiscale accumulator can change execution. A single-scale K256 command
cannot simply be credited with all local scales for free. Conversely, issuing
one full-width matrix operation per run is not the only possible hardware.

Logical sampled-source storage, including two-byte atom maxima, is:

| Representation | Bytes |
|---|---:|
| Raw BF16 without headers | 20,127,744 |
| Optimistic lossless cell control | 16,539,657 |
| Eleven-bit carrier | 13,925,376 |
| Early INT8 with source maxima | 10,151,424 |

The carrier saves about 30.8% against raw and 15.8% against the tested lossless
control, but stores about 37.2% more than early INT8. Lossless controls omit
access indexes and encoder work. Every per-atom 2/16/32/64/256-byte alignment
alternative is preserved. These numbers do not account for a physical bank
mapping, decoded caching, line-buffer reuse or encoder/decoder work.

## Decision and remaining practical gate

This evidence rejects treating every convolution as needing delayed numerical
freedom. It also rejects interpreting a mismatch from late codes as necessarily
worse quantization: the cheaper early-scale policy has lower source SSE here.
The relevant comparison is now the cost/quality tradeoff among a raw line buffer
with final quantization, a late-compatible carrier, and early source quantization
with paid scale reconciliation or independently scaled products. Existing
nine-bit POT-compatible storage remains another required control; this probe
does not establish an advantage over it.

Native FP8 support is not arbitrary INT8 support. The K256 integer execution is
a proposal; the native 256-byte input and 128 FP32 outputs are not widened.
No chip-energy, device-cycle, new task-quality or main-topic novelty claim follows.
Do not extend this scalar gather argument through Winograd arithmetic unchanged.

All per-query statistics and independent full saved-source replay are in the
[evidence capsule](statistics/2026-12-09-late-convolution-query/README.md).
