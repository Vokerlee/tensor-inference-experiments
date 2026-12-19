# When a component removed by normalization still controls a decision

The [public-panel audit](../2026-12-19-panel-hint-receiver/README.md)
supplies the matrix, input alphabet, residuals, margins and receiver
tests. Here the controller must compute the choice from the same
activation stream. The prediction is that a common offset eliminated
by LayerNorm can still be necessary to resolve a tie if the selected
contrast continues to change. Fixing the output at selection should
remove that dependence.

## Protocol

Each step supplies two independent ternary inputs in {−1, 0, 1} with sums
M0 and M1, and two independent binary inputs with sums D0 and D1.
After step k, freeze indices i and j. At T the panel outputs are
(Mi + Dj, Mi − Dj) divided by T using the final sums. The controller owes
only the terminal decision after the late residual. It cannot reread the
stream. It must store every input-dependent value needed between steps,
including the selected index. The selection occurs within update k.
The time and rule are public.

Index i identifies the larger common sum at k, with index zero winning ties.
Three graph definitions differ in how they choose j.

- **Primary** chooses the larger contrast and breaks ties by index zero.
- **Tie** chooses the larger contrast and uses i on equal contrasts.
- **Common** always uses i.

Only the tie policy is the target of the split implementation below.
Changing a rule can change answers. The three rules isolate dependencies
and cannot substitute for each other without a separate accuracy check.

For centered normalization the mean squared output after adding
(q, −q)/T is (Dj + q)² / (T² + (Dj + q)²) with integer q from 0 to T.
Acceptance is required up to 1/2, rejection above 1/2 + 1/(8T).
Consecutive attainable values across this boundary force different
answers. The other receivers use the earlier ReLU controls unchanged.

## Minimum peak states

| T | k | Receiver | Primary | Tie | Common |
|---:|---:|---|---:|---:|---:|
| 6 | 6 | Centered | 19 | 19 | 210 |
| 7 | 6 | Centered | 21 | 208 | 210 |
| 8 | 6 | Centered | 21 | 208 | 210 |
| 8 | 6 | ReLU, variable residual | 1,365 | 1,477 | 1,542 |
| 8 | 6 | ReLU, fixed residual | 441 | 441 | 383 |

One subsequent input is enough to make the tie observable. Holding
T = 8 fixed also gives equality at k = 8 (30 states for both primary
and tie) and a difference at k = 7 (27 and 322). A common increment
on both contrast channels after selection preserves their equality.
The effect depends on legal differences between future inputs.

## Accounting for the selector

Keep the tie graph, centered receiver, T = 8 and k = 6 fixed. In the
split control an independent circuit sees the common inputs and emits
one comparison bit during update k. A second circuit sees the contrast
inputs and this pulse. There is no persistent public bit after that update.
The table reports exact minimum counts at each cut in each design.

| Stored state after step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint controller | 1 | 20 | 81 | 208 | 190 | 96 | 14 | 16 | 9 |
| Contrast circuit with supplied pulse | 1 | 4 | 9 | 16 | 23 | 24 | 14 | 16 | 9 |
| Comparison circuit | 1 | 5 | 9 | 13 | 10 | 6 | 1 | 1 | 1 |
| Pairs of separate states | 1 | 20 | 81 | 208 | 230 | 144 | 14 | 16 | 9 |

The contrast circuit needs five bits if a pre-existing producer supplies
the pulse in time. A dedicated comparison circuit takes four more bits.
A single joint encoding needs eight bits. Even just packing the two
separate labels together in one field at each cut takes eight bits
at peak, since the maximum simultaneous product is 230. Joint minimization
reduces that count to 208 without saving another field bit.
This comparison excludes combinational work, data routing, packing logic
and memory alignment. It supplies no device timing or energy result.

## Verification and limits

[The audit](audit.py) visits all reachable sums and merges terminal
states by their answer vectors. Working backwards, states have the same
label exactly when each next block leads to equal successor labels.
Full support and single-valued decisions make these partitions realizable
at every cut. A second implementation checks both disclosure times for
T = 2 by enumerating raw streams, explicit matrix rows and residuals.
The script also checks a separate counting formula for the centered tie
case at every tested cut with T > k.

For a relaxed centered decision, the audit varies the common tie value,
the late residual and both tail sums. The largest overshoot above T of
one reachable total when the other is at most T is exactly T − k.
This tests whether the common inputs may be ignored entirely. It does
not minimize states for ambiguous answers. No trained data are used.

[Hosted CPU audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50520450781)
used CPython 3.12.3 with the standard library. The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50520296957)
preceded the split-circuit and shared-tail checks. Both use the same
construction. [All counts](counts.json) include ten length and deadline
pairs. Run from this directory with the earlier audit present.

```sh
python3 audit.py > /tmp/activation-tie.txt
tail -n 1 /tmp/activation-tie.txt | cmp - counts.json
```
