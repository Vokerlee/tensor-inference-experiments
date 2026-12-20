# Can sparse exact lanes reduce the size of matrix feedback?

The [GRN/FC2 and long-Wan comparison](../2026-12-20-grn-fc2-feedback-precision/README.md)
already gives the tested strong static BF16 or FP16 plans one
256 B beat per write and reload. The
[metadata frontier](../2026-12-20-feedback-lane-metadata-frontier/README.md)
finds no service gain from adaptive whole-vector format choice.
This replay checks whether one can use only a logical 128 B
slot by keeping most lanes in a low-bit code and preserving
selected FP32 coordinates exactly. Two such allocations can
share a 256 B reservation. This does not imply a half-cycle
port, a speed gain, or legal coalescing of independently
timed transactions.

## Frozen menu

Use the reference FP32 accumulation order, ConvNeXt K128/K256
checkpoint boundaries and the Wan pairs at blocks 8/16 and
24/32. Keep the existing ConvNeXt BF16 output tolerances
of 1/128 and 1/256 and the Wan RMSNorm and temporal contrast
thresholds of 1/128 and 1/16. Reproduce the archived
BF16/FP16 decisions before comparing new formats.

A compressed slot has one power-of-two scale and INT4 or
INT8 codes for the inlier lanes, with original FP32 values
replacing the codes at selected coordinates. Choose the
maximum number of escapes that fits an actual 128 B record.
A per-row mask pays one format byte, a 16-bit scale, the
lane bitmap and four bytes reserved for propagated error
state. The reserved state is not a calibrated safety
certificate. Check two prefix-only ranks: highest conversion
error under the covering scale, and highest magnitude
with the remaining scale recomputed after removing those
coordinates. Both use a deterministic index tie break.
The fixed-mask control ranks lanes by aggregated conversion
error from the first half of each capture group and freezes
the mask for its held half. It gets an implicit mask and
format as favorable static metadata. No route pays for a
second matrix multiplication. Record widths, bitwise escape
recovery and actual receiver outputs.

Within the half-slot constraint compare with every supported
uniform low-bit pair (INT4 and, when there is room for its
scale, INT8). The ordinary whole-beat control is free to
specialize by block and checkpoint. The low-bit selection
ranks are causal with respect to the current feedback vector,
but do not certify its unknown suffix. Their measured quality
is a screen for a prospective policy. Packing, selecting
lanes, decoding and merging streams require service that
would need to be charged before claiming a calendar gain.
