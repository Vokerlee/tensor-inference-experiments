# Early and late operator certificates on captured operands

This replay uses the same 96 low-bit activation cases and full-source labels
from the [captured scale frontier](../2026-12-16-captured-scale-receiver-frontier/README.md).
The probe applies clamped L2 normalization to the projection output. The
three monitored input moments characterize the original activation, the
decoded candidate, and their overlap. A late certificate also sees the
candidate output norm. The early variants substitute a lower bound from
one or four weight-row dot products, selected by static row energy.

Four fixed weight metrics were prepared without activation data: scalar
Frobenius, an output-Gram row-sum spectral bound, three reweightings of that
bound, and input-Gram diagonal absolute row sums. The audit independently
reconstructed the prepared metrics, activation moments, products, and the
root-free clamp and angle tests.

| Minimum cosine | Reference label passes | Any of the tested early or late certificates passes |
| --- | ---: | ---: |
| 399/401 | 2 | 0 |
| 143/145 | 26 | 0 |
| 63/65 | 60 | 0 |
| 4/5 | 96 | 0 |

At the late cut the weighted row-sum metric proves the clamp branch for
11 of 96 cases, and the input-diagonal metric for 15. Their angle tests
then reject every such admission at the tested thresholds. The unweighted
row-sum and Frobenius metrics never establish the clamp branch on these
cases. Neither early probe reaches that branch. A failed certificate in
this comparison leaves the actual result undecided.

Four separate geometric fixtures verify a tangent witness, an indistinguishable
clamp crossing, a degenerate axial interval, and radial shrinkage into the
clamp. All four corrupted controls are rejected. The failed initial job used
the wrong parent audit counter name; the corrected auditor reads the recorded
field, and the produced `cases.json` is byte-identical across the two runs.

This is a fixed decoded-real comparison on a single archived image with an
imposed receiver. The tested aggregate prepared metrics and one or four
row probes give no practical admission gain here. This leaves other
information interfaces open, including already emitted partials and
operator-specific weighted moments. Probe arithmetic, state lifetime,
downstream accuracy and target hardware costs require independent evidence.

The [verification record](index.json) binds the source and retained records to
the [corrected hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49680148391)
and the [initial job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49679974828).
