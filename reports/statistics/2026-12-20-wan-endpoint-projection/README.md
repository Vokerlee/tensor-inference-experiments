# Endpoint projection reuse at a late Winograd plane

The [temporal reader calendar](../2026-12-20-wan-window-reader-calendar)
keeps the first frame live until the third arrives because both enter
Winograd plane zero. In temporal F(2,3) that plane is
(W_0(d_0-d_2)). The next tile uses (W_0(d_2-d_4)), so a cache of
endpoint responses (W_0 d_i) can supply both differences. Its first
response is also the first temporal contribution to the direct
contraction under a compatible arithmetic contract. This test asks
whether the source can actually be released earlier at equal quality.

The operands are the 12 [native overlapping Wan regions](../2026-12-18-convolution-overlap)
and their prepared W8 coefficient panels. Evaluating 128 and 256
output channels tests one- and two-panel state. The widths share the
same source captures. We replace plane zero only; the other planes
use the same rounded operands and transformed weights in every run.
The reference is the original decoded-BF16 direct contraction using
the same physical weights. We measure both the per-position RMSNorm
and the imposed subsequent temporal difference.

## What survives finite arithmetic

At 4, 6 and 8 bits, a single offline covering grid per tap aligns the
three even frames. Integer arithmetic gives exactly the same plane
product whether the two endpoint codes are multiplied separately and
subtracted or their difference is multiplied once. Aligning the tap
scales gives signed endpoint bounds of 17, 18 and 21 bits on these
captured inputs. No plane-zero activation difference exceeds its
corresponding signed code limit under that grid. The ordered FP32
tap sum and an FP32 subtraction of endpoint sums agree bit for bit
for all 27,648 checked values. This demonstrates the equivalence on
the shared-grid contract. Its scale uses all three endpoints and
cannot be obtained from the first frame in that contract.

The causal controls either use the first frame to set that shared
grid, encode each frame on its own available grid, or compute its
endpoint from literal BF16 activations on K128 blocks. The last two
can begin without waiting for the future frame. They change the
plane quantization contract relative to the ordinary adaptive plane.

| Output width | Eight-bit plane-zero policy | Median relative error after RMSNorm | Windows at or below 1/128 |
|---:|---|---:|---:|
| 128 | Ordinary adaptive plane | 0.781% | 6/12 |
| 128 | Separate endpoint grids | 0.791% | 6/12 |
| 128 | Literal BF16 endpoint | 0.778% | 6/12 |
| 128 | Shared grid, offline | 0.792% | 6/12 |
| 128 | Grid from first frame | 2.449% | 3/12 |
| 256 | Ordinary adaptive plane | 0.738% | 8/12 |
| 256 | Separate endpoint grids | 0.749% | 8/12 |
| 256 | Literal BF16 endpoint | 0.737% | 8/12 |
| 256 | Shared grid, offline | 0.746% | 8/12 |
| 256 | Grid from first frame | 2.282% | 4/12 |

Only eight of the twelve eight-bit regions avoid later clipping with
the first-frame scale. No tested policy reaches 1/128 after the
diagnostic normalized temporal difference. The RMSNorm counts are
therefore receiver-specific. They do not certify the full decoder.

A finite ambiguity check searches one BF16-neighbor change in the
first endpoint with the second fixed. Preserve the covering scales by
retaining the extremal lanes of both the endpoint and the later
difference. In six regions at least one such change preserves every
early endpoint code but changes the ordinary late plane code and its
product. The same six regions are found at both widths. These are
constructed diagnostic neighbors of captured inputs, not extra
observed samples. This establishes that the early codes and their
projection do not in general determine the exact adaptive late
projection. The test does not establish a change of receiver-level
format admissibility.

## Do the saved reads pay for the extra work?

A sequence of (T) tiles uses (T+1) endpoints for its (T) plane-zero
products. Including the other planes, it uses (4T+1) endpoint or
plane products instead of (4T). The extra endpoint is charged at the
stripe boundary. Literal BF16 takes two K128 issues for each endpoint
packet instead of one K256 issue. The calendar retains reusable
endpoint states through the last subtraction and pays for the source
port, extra difference, inverse, ending read and any backing traffic.

| Arena / intake pitch / read B per tick | Direct, raw | Stock Winograd, backing allowed | Reuse with 32-bit state, backing allowed | Literal BF16 endpoint, backing allowed |
|---|---:|---:|---:|---:|
| 12 KiB / 640 / 32 | 3,510 | 5,656 | 4,887 | 4,896 |
| 16 KiB / 384 / 128 | 2,122 | 2,273 | 2,320 | 2,428 |

At 12 KiB the endpoint schedule still needs backing. Its 23,040 B
backing inventory is lower than the stock backed route's 50,688 B.
It also finishes before the prior best stock mixed packing/backing
range of 5,537–5,656 ticks at this profile. Direct is faster and
uses no backing. At 16 KiB the stock Winograd route fits raw and the
endpoint changes lose. These budgets use one N128 output panel and the
same fixed frame arrivals as the previous calendar. The two-panel
case above is numerical evidence, not a second physical schedule.

The result supports a conditional way to advance an endpoint operand
read and a limit on exact reuse with independent post-transform
rounding. It does not show a win over direct for the tested profiles.
The K256 issue rates, ready weights, frame cadence, and backing
service are assumptions. No actual accelerator timing or final video
quality is measured.

## Reproduction

[Hosted run 50549921477](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50549921477)
preserves [result.json](result.json) with numerical witnesses, state
widths, and matching calendars. The first run used only quantized
endpoints, and the second added the literal BF16 control.

```sh
python scripts/wan_endpoint_projection_reuse.py --output results/wan-endpoint-projection
```
