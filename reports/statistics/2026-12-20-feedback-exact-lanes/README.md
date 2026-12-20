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

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50647152169)
reproduces the archived controls on the [short
ConvNeXt](result-grn.json) and [long Wan](result-wan.json) graphs.
The following ConvNeXt table counts the 96 held rows, 32 per
block. A pass requires both checkpoint records to fit
128 B and the same final BF16 comparison to meet the
declared threshold. The FP16 control is shown separately
because its record fits one 256 B transaction but not a half-slot.

| ConvNeXt record | Stored bytes | Pass at 1/128 | Pass at 1/256 |
|---|---:|---:|---:|
| Uniform INT8 | 98 | 47 | 14 |
| INT8 + four exact lanes, rank by rounding error | 127 | 51 | 20 |
| INT8 + four exact lanes, recenter after removing largest magnitudes | 127 | 96 | 56 |
| INT8 + ten fixed exact lanes, calibration mask | 128 | 50 | 19 |
| Tested INT4 and INT4 plus exact lanes | At most 128 | 0 | 0 |
| Uniform FP16, 96 active lanes | 192 | 96 | 95 |

The 127 B 96-lane record includes the format byte, scale,
bitmap and four reserved error-state bytes. The paired
fixed BF16/FP16 choices from the existing compiler menu
already meet the stricter threshold with one full beat
per checkpoint. Thus the useful result is a logical
half-slot on the looser archive contract. A speed
improvement would require a feasible address and port
schedule that makes use of it.

In full-width Wan, the INT8 payload and scale by themselves
exceed 128 B. The 126 B adaptive INT4 record can preserve
eleven exact FP32 lanes. No tested half-slot INT4 variant,
including the fixed calibrated mask given the implicit
descriptor, satisfies both comparisons on any of the twelve
regions at either checkpoint pair. Whole-beat FP16 still
passes everywhere. This limits transfer from the short,
96-active-lane shape to a full-width long contraction.

## Causal certificate check

The [follow-up CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50647355978)
tests the successful recentered ConvNeXt recipe with
the [existing scalar maximum guard and a scalar L2 control](result-guard.json).
Both grant the 64-lane absolute maxima used to enclose unread
products without charging observation work. The L2 version
carries an outward-rounded FP32 radius for earlier feedback
and compares a BF16 rounding interval to a conservative
lower norm of the reference. Its BF16 charge uses an
upper spacing over the reachable magnitude interval.
These are conditional bounds under the specified finite
arithmetic and suffix enclosure. They do not reconstruct
the unseen GEMM or reveal a native receiver result at the save.

Neither guard admits either checkpoint on any of the 192
rows, at either inherited tolerance, even with those
maxima supplied. Its rejected control preserves FP32
feedback. Thus the tested ranks provide a promising
*empirical* half-slot on the short capture, while the
tested early certificates do not authorize deployment.
No model-tick or map-level gain is established.

Reproduce with
`python3 scripts/feedback_exact_lanes.py --case grn --output result-grn.json`,
with `wan` for the other graph, and
`python3 scripts/feedback_exact_lanes_guard.py --output result-guard.json`.
