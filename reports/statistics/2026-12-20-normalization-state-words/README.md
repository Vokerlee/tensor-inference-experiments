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
