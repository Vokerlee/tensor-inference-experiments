# Which bit should arrive before the panel choice?

The [late-gradient comparison](../2026-12-18-shared-activation-hint-release/README.md)
charged the storage of specific placements. Here we permit any deterministic
summary and count the decisions it must preserve. The [vector join study](../2026-12-16-conv-vector-join/README.md)
also changed the operation following a matrix calculation. This independent
finite construction reuses neither capture. It isolates the choice of hint
under exactly specified inputs, outputs and deadlines.

## Prediction and controls

For a fixed matrix, exchanging two channels' common offset for their
contrast in the hint should help when the receiver subtracts the mean.
For an uncentered comparison, the larger alphabet of common offsets
should instead favor identifying the common component. We compare all
seven unordered nonempty binary partitions, no hint, and the complete
panel identifier. All candidate encoders see the same inputs and must
produce the same required decisions.

At each of T = 8 steps, two independent common inputs are in {-1, 0, 1}
and two independent contrast inputs are in {0, 1}. Let M0, M1, D0, D1
be their sums. Matrix panel ij has two outputs (Mi + Dj, Mi − Dj)
divided by T. All four panels use the same stream. A public hint at
cut h identifies a group. The public panel identifier arrives just after
input 6. Both remain available. The final receiver context arrives after
input 8. Input combinations, panel requests and contexts have full joint
support. A cut includes the summary immediately before its announcement.

Each answer certifies whether replacing the receiver output by zero is
allowed. Accept up to the stated threshold, reject above it plus 1/(8T).
The integer comparisons in [audit.py](audit.py) verify that no attainable
score is inside the open ambiguity region.

- **ReLU.** Add a residual (q, −2T)/T or its swap for every integer q
  from −T to 3T. Apply ReLU and test the maximum at 1.
- **Centered.** Add (q, −q)/T for every integer q from 0 to T. Apply
  two-channel LayerNorm with unit gain, zero bias, population variance
  and epsilon 1. Test the mean squared output at 1/2.
- **Fixed.** Use the ReLU test with only residual (0, 0). This removes
  the ability to probe each channel independently.

## Exact minimum peak states

At h = 0 the binary hint can be either i or j, or any of the five
remaining partitions. Entries are worst-case counts over public groups.
Each receiver has its own output criterion. Compare columns within a row.

| Receiver | No hint | Hint i | Hint j | Best other binary partition | Early full panel |
|---|---:|---:|---:|---:|---:|
| ReLU | 8,281 | 637 | 1,183 | 8,281 | 153 |
| Centered | 49 | 49 | 9 | 49 | 9 |
| Fixed | 781 | 69 | 81 | 81 | 9 |

The preferred hint reverses when centering removes the common offset.
For ReLU the minimum fixed field drops from 14 to 10 bits with i. For
the centered receiver it drops from 6 to 4 with j. These counts exclude
the public control wire. Storing the binary hint separately adds one bit
to that implementation and leaves both comparisons favorable at h = 0.

| Hint release h | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReLU, i | 637 | 637 | 637 | 784 | 2,025 | 4,356 | 8,281 |
| Centered, j | 9 | 9 | 9 | 16 | 25 | 36 | 49 |

Cut two is the last release retaining the minimum state count for both.
With ReLU, 784 states at cut three still fit in ten bits. A state-count
change need not change a field width. With fixed residuals even the
no-hint count changes substantially, despite identical weights.

## Why the enumeration is exact

Two histories may share a state precisely when every allowed common
continuation gives identical answers. The test is single-valued here.
Classify terminal results by their answer vectors, then move backward
using the ordered list of successor classes for every fresh input.
Joint labels are tuples of panel classes evaluated on one shared history.
A difference in one component has a witnessing request and suffix.
Equal labels stay equal under a common next input. Public information
can drop components immediately. Therefore the maximum layer count
is both necessary and achievable with unrestricted transitions.

The independent small check enumerates raw streams at T = 2 using the
explicit eight matrix rows, every suffix, panel and context. It compares
all cut counts for every partition with the backward algorithm.
Neither check measures the work of encoding a state, training quality,
storage alignment or cycles. This result is specific to the declared
finite alphabets and controller information. A selector computed from
the prefix would need a different set of legal futures.

## Reproduction

[Hosted CPU audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50518912489)
used CPython 3.12.3 with the standard library. From this directory run

```sh
python3 audit.py > /tmp/panel-audit.txt
tail -n 1 /tmp/panel-audit.txt | cmp - counts.json
```

[All counts](counts.json) include every partition and cut. Each entry
in `cut_counts` takes the maximum over the groups known at that cut.
`peak_by_release` combines the three successive information regimes.
For `early`, h is when the complete identifier arrives.
