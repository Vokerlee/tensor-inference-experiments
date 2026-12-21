# A shared rounding phase for integer F(2,3)

The [phase-return check](../2026-12-21-winograd-phase-return/README.md)
sends two bits for the shared reduction in each
independently treated triple. This control uses
the original integer source transform and the
weight transform scaled by two on both axes.
These transforms restrict the residues of the
sixteen reductions jointly. The reference
rounds each integer plane to the nearest even
integer with ties to an even code, and then
applies the inverse. The source and weight
transforms themselves have no intermediate
rounding.

The check verifies the 144 impulse generators
and builds representatives of all 256 attainable
plane residue patterns modulo four using at
most nine source channels. With fixed filters,
two five-channel impulse inputs give identical
eleven exact paired returns. Their separately
rounded output tiles are respectively
`[0, 0, 0, 0]` and `[4, 4, 0, 0]`
in the scaled transform units. This is a
same-observation witness using actual raw inputs,
instead of treating the transformed plane
coordinates as independent.

The low bit of the middle plane is already
visible in one paired return. Its high bit
modulo four is sufficient to determine the
correction to the unrounded inverse. If the
low bit is zero, the correction is zero.
Otherwise exactly one output corner changes
by plus or minus four. The four constructed
C128/N128 tiles match the separate reference
on all 512 lanes. In those controls 191 lanes
need a correction. That count is an arithmetic
check, not a workload frequency estimate.

The tag fits `2 * paired_sum + phase_bit` as
an exact binary32 integer for the earlier
symmetric INT8 K256 envelope. In the 13-tick
abstract calendar the four required returns
arrive at ticks 3, 4, 5 and 6. The last update
of each output is at ticks 7, 12, 14 and 14.
This leaves one tick for decoding before
the first corner's last update. A direct
retention scheme uses five bits of live
metadata per lane before the correction
choice, or 80 B across 128 lanes before
alignment. Local operand and output
registers still count separately. Preserving
the calendar assumes the correction can
be fused in the last inverse update of its
chosen corner, with no second bank access.
It also assumes a mid-K phase tap and exact
integer partial sums. The check does not
measure these implementation latencies.

```sh
python3 -B scripts/check_winograd_joint_phase.py --output /tmp/winograd-joint-phase.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50832495276)
at `5f8670e1091a8cd5644715d3eb303bf228a67aa6`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
