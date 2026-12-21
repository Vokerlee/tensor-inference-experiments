# Whole K128 masks at the archived ConvNeXt GRN/FC2 cut

Use the 36 positions in three [archived GRN/FC2 layers](../2026-12-16-archived-grn-fc2-credit/README.md).
Keep the reconstructed binary32 GRN activation, decoded W8
weights, prepared offset and decoded-real projection reference.
The local tolerance is relative output L2 error with the
reference numerator and squared norm calculated exactly on an
integer grid. It is the same local diagnostic as the parent
study, with tolerances fixed at 1/64, 1/128 and 1/256.

The contraction covers three K128 packets in two original
RHS groups of widths 256 and 128. Compare these action families:

- **Precision only.** Every original coordinate is computed.
  Use the original widest route or an INT8 covering dyadic
  step within each RHS group. Give the optimistic control
  every successively coarser dyadic step through the first
  all-zero representative in each group.
- **Implicit zeros.** Use the same precision choices and permit
  omissions of complete represented-zero packets, with no
  explicit mask.
- **Mask only and joint.** Enumerate all subsets of the three
  whole packets. The mask-only action keeps original activation
  precision on the rest. The joint family also permits the
  same INT8 scale choices recomputed on the retained values
  of each existing RHS group. No column moves between groups.
- **Fixed and certified controls.** Allow the best common
  mask and precision action per layer retrospectively on all
  twelve positions. Separately test a signed 32-value
  interval bound on the error. Check that bound both with the
  exact reference norm and with a lower bound from the same
  source-side observations.

The reference has 108 modeled issues. For the alternatives,
one wide K128 packet needs one issue, while a nonempty
narrow K256 group can use one issue in its original RHS
context. For the physical skip controls, a group that becomes
entirely inactive uses no issue. A logical prepared RHS group
is counted once per four-position cohort if any selected row
needs it. Among equal-issue actions, the replay minimizes this
logical count. Actual setup, tag lookahead, and weight-bank
service remain outside this issue model.

| Relative L2 tolerance | Precision only | Implicit zeros | Mask only | Joint | Fixed joint | Certified joint |
|---|---:|---:|---:|---:|---:|---:|
| 1/64 | 80 | 80 | 108 | 80 | 96 | 108 |
| 1/128 | 94 | 94 | 108 | 94 | 108 | 108 |
| 1/256 | 108 | 108 | 108 | 108 | 108 | 108 |

All controls keep all 18 logical RHS groups. The joint route
improves none of the 36 rows over the tuned precision-only
control at any checked tolerance. The smallest relative error
of any nonempty explicit K128 mask, even after allowing
quantization of the retained values, is about 15.45%.
The certificate still admits no issue reduction with the
exact reference norm. Thus lack of a good omission detector is
not the reason that the joint route fails here. The exact
precision-only gain does expose a separate problem for cheap
receiver certificates.

This is an archived local-projection diagnostic on selected
positions from one image. It assumes the declared issue
geometry and admitted action menu. It does not measure chip
time, network quality or performance of a different layout
that can skip subpacket work. Existing formats and prior
control data are reused without a model run.

```sh
python3 -B scripts/check_grn_packet_masks.py --output /tmp/grn-packet-masks.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50846559776)
at `3bdfec1a8e90f87cd06b176831afc333d9252240` produced
[result.json](result.json). The restored capsule and result
matched their recorded SHA256 values.
