# An energy-matched convolution cell can still need a wide fallback

This replay uses 12 archived Wan temporal windows from six
operators and the fixed W8 filter banks and E4M3 activation
representations of the [joint-cell audit](../2026-12-18-wan-joint-temporal-cells).
Each window uses its captured BF16 source and one existing
near-threshold source from the same joint code cell. The latter
is selected offline from the saved code-cell and affine-moment
paths. It is an adversarial test of an observer. The 24 seeds
represent twelve windows with two input states each.

The computations use the declared wide direct K128 and narrow
K256 FP32 fragment accumulation, and the same difference of
two independently RMS-normalized temporal outputs. Both
encoded candidates stay fixed in each source comparison. The wide
reference output is re-evaluated on each native input. The lattice
allows one additional fractional bit where present in native BF16,
so half-unit Householder offsets can be tried without changing
the physical source scaling.

## The transform's energy measurements constrain specific covariances

A common orthogonal lane move preserves the raw and transformed
Gram matrices. Permuting complete tuples within a joint code
signature also preserves every residual multiset and the two
residual Gram matrices. A four-lane positional reflection uses
two lane pairs with equal sums of lane indices. It preserves
the affine positional moment along with the source Gram.
The grain-32 search enumerates all even-offset compatible pair
candidates in this stencil family. The grain-256 search evaluates
neighbors in two sorted orders of pair sums. Every move must
respect exact tie cells, fixed extrema and native representability.

The energies actually tested by the observer require fewer
covariances. When only one raw stream changes, preserving its
norm and its inner products with the other streams present in
its Winograd transform rows preserves all raw and transformed
energies. In the temporal transform the interaction edges are
`(0,2)`, `(1,2)` and `(1,3)`. A swap in frame 0, for example,
can exchange two values with the same frame-2 neighbor and still
preserve the residual histograms in both views. The analogous
check for frame 3 uses frame 1. Single-stream reflections can
also fix sums and the first positional moment, with a much
smaller set of required orthogonalities than a full Gram test.

## A two-lane counterexample

In call 63, pair 1, an archived near-threshold source has
Winograd relative error about 6.26520% at this receiver. One
native swap moves it to about 6.24842% and leaves direct im2col
outside the limit in both states. At 1/16, one state requires
the wide fallback and the other admits Winograd.

Both states have identical E4M3 codes and scale headers in
both views. Every raw and transformed stream keeps its signed
sum, exact source energy and complete signed residual multiset
in each packet. The per-stream residual energy is therefore
also identical. The swap changes cross-stream Gram entries.
This is a counterexample to uniform admission based on both
code messages plus these scalar energy and residual observations.

The single swap moves two values at lanes 1,035 and 1,111,
within the same 128-value ingress beat. Symmetric summaries
of completed beats also agree for the affected streams. The
positions lie in different 32-value subgroups, so subgroup
sums distinguish this particular pair. The two positions have
the same parity. A whole-beat alternating sum also agrees.

## Stronger observation families

| Invariants tested in both views | Grain | Valid moves in search | Replayed endpoints | Seed cases with a changed admission |
| --- | ---: | ---: | ---: | ---: |
| Joint code-signature swaps, full Gram and residual multisets | 256 | 227 | 91 | 0 |
| Positional reflection, full Gram | 256 | 6 | 8 | 0 |
| Positional reflection, full Gram | 32 | 0 | 0 | 0 |
| Single-stream swaps, energies and residual multisets | 256 | 109 | 79 | 1 |
| Single-stream positional reflection, energies | 256 | 9 | 12 | 0 |
| Single-stream positional reflection, energies | 32 | 0 | 0 | 0 |
| Single-stream same-parity swaps, energies and alternating sums | 32 | 12 | 12 | 0 |
| Single-stream positional reflection, energies and alternating sums | 32 | 0 | 0 | 0 |

The grain-32 same-parity swaps preserve both the energy and
the alternating sum in each subgroup. Their largest relative
error change is about 0.0123 percentage points. They do not
change a decision at the five tested tolerances. Among the
enumerated grain-32 positional candidates with the additional
alternating constraint, none survives both finite code cells.
That result limits the evidence to these motion families. It
leaves the combined energy-and-alternating guard unresolved on
the larger joint cell.

## Scope and reproducibility

The selector obstruction concerns the tested observation
levels and a common reference tolerance. The retained starting
states, search widths, covariance constraints and fitted
directions define a finite witness family. A family that finds
no changed decision leaves its full feasible cell open. Neither
the witness search nor re-encoding both source views is charged
as a free component of a deployed selector. The study describes
numerical feasibility independently of end-to-end video quality,
device latency or energy.

The [full Gram replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50196512575)
and the [sparse-interaction replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50196886341)
agree on the overlapping endpoints. The
[independent verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50197371206)
reconstructs 202 endpoints and checks both encoded messages,
20,592 packet-energy equalities and 1,010 decisions. The
[archive](index.json) binds 50 frozen source objects and stores
native patches, checked receiving error intervals and all
retained endpoint families.
