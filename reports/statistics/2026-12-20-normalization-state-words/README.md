# Which normalization state must survive a fused operand feed?

The [banked SDXL schedules](../2026-12-20-sdxl-banked-reconstruction/README.md)
conditionally rebuild GroupNorm and SiLU at the matrix input. They
have no native SDXL words to validate the arithmetic. This experiment
checks that the partition between saved state and recomputed
values preserves the intended operation boundaries. It uses both a
controlled SDXL-shaped arithmetic test and native output words from
an independently archived LTX graph.

## Fixed tests

In the controlled test, keep 512 BF16 channels and 32 spatial
GroupNorm groups, with 8×8 sample tiles instead of the full
SDXL map. Generate finite dyadic source, scale and shift values
with a fixed seed and use the archived GroupNorm epsilon. Reduce
each full fixture group to FP32 mean and reciprocal standard
deviation. The baseline uses FP32 centering, scaling and
separate affine multiplication and addition. It rounds GroupNorm
to BF16 before SiLU and rounds the SiLU result to BF16.
The regeneration path serializes both statistics per group and
reconstructs the same words at repeated addresses in a 3×3
channel-outer K128 lowering. Check a fixed dyadic receiving
contraction after both FP64 accumulation and final BF16 rounding.
Its weights are a test fixture. It does not reproduce SDXL
parameters or native kernels. Stress the arithmetic by moving the
BF16 boundary, changing the affine association, narrowing the
statistics, and deliberately attaching the statistics of the next
fixture tile to the current source.

For the native control, reuse the two
[bit-checked LTX cuts](../2026-12-20-ltx-native-silu-order/README.md),
including the residual predecessor, at both captured resolutions.
The independently captured reference is the centered BF16 source
patch of the following convolution after RMSNorm, timestep
modulation and SiLU. Reconstruct the existing gain and shift from
the same authenticated tensor slices. Verify their hashes against
the stored manifest and cap the fetch at the exact previously
recorded payload. Load no checkpoint file and retain no weights.
Compare the existing inverse RMS arithmetic, serialization of the
inverse RMS in FP32 or BF16, and changes to normalization or affine
rounding. The measured target is the native SiLU output, before
the following matrix operation.

Use represented 32-bit words to compare BF16 payloads, including
signed zero. Report changed-word counts and relative Frobenius
discrepancies, with separately identified comparisons to an exact
control and to native LTX output. Do not infer native SDXL
equivalence from the controlled GroupNorm replay or native
LTX equivalence from unchanged real-valued formulas.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50644402399)
used only the declared shape archive and authenticated LTX ranges.
The [controlled GroupNorm record](result-sdxl.json) covers four tiles,
144 gathered matrix rows, 663,552 BF16 operand occurrences, and
1,728 BF16 result words. Several operand occurrences refer to the
same source position because the 3×3 windows overlap.

| Controlled GroupNorm variant | Changed operand words | Relative operand discrepancy | Changed BF16 result words |
|---|---:|---:|---:|
| Saved FP32 statistics, same source and boundaries | 0 | 0 | 0 |
| Statistics narrowed to BF16 | 134,683 | 0.228% | 923 |
| Omit BF16 rounding between GroupNorm and SiLU | 166,315 | 0.305% | 1,040 |
| Round the affine multiply and add together to FP32 | 9 | 0.000087% | 0 |
| Expand centering into an affine shift | 11 | 0.000087% | 0 |
| FP32 statistics from another tile | 647,540 | 35.573% | 1,721 |

A fixed FP64 contraction detects a difference in the two alternative
affine orders even on the outputs that eventually round to the same
BF16 words. Hence equality after a later cast on one receiver does
not certify equality of the operand supplied to another receiver.
The contraction with the declared ordering agrees exactly over
both kinds of checks.

The [LTX result](result-ltx.json) covers 327,680 native BF16 words
from two graph cuts at each of two resolutions. Both resolutions
come from one source clip. The existing arithmetic and the
serialized FP32 inverse RMS each reproduce every native output
word. The preserved-state variant serializes a rounded inverse
computed from the checked source, rather than modeling the device's
reduction order or its publication time.

| LTX variant | Changed native BF16 words | Relative discrepancy across the four cases |
|---|---:|---:|
| Saved FP32 inverse RMS, same rounding | 0 | 0 |
| Inverse RMS narrowed to BF16 | 57,219 | 0.361–0.388% |
| Omit BF16 rounding after RMSNorm | 58,799 | 0.340–0.362% |
| Fuse the BF16 affine multiply and add | 86,803 | 0.321–0.340% |
| FP32 inverse RMS from another position | 317,348 | 13.401–20.835% |

The observation distinguishes a shared source and sufficient
statistics from a shareable finite-arithmetic implementation.
A lossless feeder needs both the statistics for the correct group
and the arithmetic and rounding of the selected reference path.
An approximate implementation needs a separate receiver-level
quality contract and scheduling comparison. Nothing in this
test supplies native SDXL inputs or outputs, device speed, or
end-to-end quality measurements.

Reproduce with
`python3 scripts/normalization_state_words.py --case sdxl --output result-sdxl.json`
or `--case ltx` with the original authenticated slice source reachable.
