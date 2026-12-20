# Transfer insertion on a shared service

The [ConvNeXt transport replay](../2026-12-20-gradient-spill-transport/README.md)
prices exact activation packets that a forward FC2 consumes before
a later gradient contraction. The [SDXL bridge replay](../2026-12-20-sdxl-shared-bridge-window/README.md)
prices a projected shortcut copied across a spatial GroupNorm fence.
This comparison tests when a paired store and restore can move among
other transfers without missing the output boundary.

## Rule and controls

For each recorded schedule, keep the exact predecessor graph and the
observed order on every service. Remove one moving task \(q\) from the
shared port's order while retaining its duration and data dependencies.
Compute earliest finishes \(E\) and remaining longest paths \(T\)
on that DAG, with \(T\) including the named task's duration. A candidate
gap inserts \(q\) after \(a\) and before \(b\). Check reachability
for cycles. For a legal gap, take the maximum of the base completion,
\(E(a)+T(q)\), \(E(q)+T(b)\) and
\(E(a)+d(q)+T(b)\), omitting absent boundary terms.
The four terms account for paths using neither, either, or both of
the insertion edges. This scores all candidate gaps from one DAG
evaluation, rather than scheduling the graph afresh for each gap.

For a pair, apply this rule to one transfer and then the other.
Test both directions. Compare with an exact enumeration of both
insertion positions, keeping all other service orders fixed. Each
transfer can move across up to three neighbouring transfers in
either direction. The selected store always precedes the selected
restore. Their existing stage-reuse edges remain mandatory.
No source, representation, codec or temporary buffer size changes.

Use the first, median and last displaced packets on both archived
ConvNeXt inputs. The shared result service has the same two 512 B
move slots and pays the published 16 B/tick transfer in both directions.
For SDXL, use the same positions on each all-retained shortcut with
32 KiB bursts and a single staging slot. Reconstruct the prior
calendars through completion hashes. Fix those selections before
evaluating the insertion order.

The free-transfer reference sets only the pair's service to zero
while preserving its original ordering edges. To test a stricter
insertion rule, freeze all other task starts from that reference
and try each pair within the live gaps. This gives a constructive
control with no retiming of neighbouring tasks. The flexible
insertion tests may instead shift other tasks while preserving all
fixed resource orders and precedence constraints.

## Results

The single-transfer calculation agrees with all 336 comparisons
against recomputing the DAG. Across the 12 archived pairs, the
exhaustive control tests 588 position combinations. Of these,
498 are cyclic with the required data or staging order.
Both sequential choices reach the local optimum for every
archived pair. None of the local searches improve the original
paid calendar.

For the first displaced ConvNeXt packet on either capture, both
32-tick transfers fit without changing the 8,094-tick boundary
after retiming neighbouring tasks. Twelve combinations do so
per capture; the frozen timestamps admit none. The middle and
last packets miss their corresponding free-transfer reference
by 32 and 50 ticks even after local reordering. Every SDXL pair
also has a positive service cost against its free-transfer
reference. An empty gap under a fixed calendar therefore cannot
rule out placement at the same deadline after retiming.

The archived pair tests have an intervening forward or spatial
cut. A separate generated graph lets the store, delayed load and
other operand refills overlap before a common residual join.
Both sequential choices stay at 40 ticks because neither single
move improves that schedule. Moving both together reaches 38.
The paired optimum swaps the store with one refill and places
the load after a different refill. This is a finite scheduling
counterexample to using the single-transfer rule as a general
pair optimizer. It is not a network accuracy or timing result.
The archived optima are local to the enumerated orders and keep
the original precision and placement; changing those choices is
outside the reported bounds.

## Reproduction

Run `python3 scripts/check_transfer_insertion_windows.py --output /tmp/transfer-windows.json`
with the pinned NumPy version. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50589247929)
produced [result.json](result.json) from
`snapshot/transfer-insertion-windows-20261220`.
