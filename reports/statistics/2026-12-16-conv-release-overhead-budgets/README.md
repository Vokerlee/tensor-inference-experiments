# Overhead budgets for convolution result-lifetime refinement

Use the [matched result-lifetime study](../2026-12-16-conv-result-release-granularity)
and its fixed im2col and Winograd numerical masks, warm source
scheme, converter, matrix and vector service. The reference is
the best four-tile sequence with whole-result reservations.
Each tile can choose whole or refined result lifetime. A uniform
policy chooses one lifetime rule per hardware path for the entire
cohort. Tile-selective control may choose different rules for
two tiles using the same path.

This study charges only incremental management work in modeled
slots. Every additional direct-site reservation incurs an
acquisition delay on the matrix gate. Publishing a partial
release incurs a notice delay on the serial vector stage,
before its credit is usable and before the next vector
operation. The final ordinary tile release incurs no extra
delay. Other costs are held fixed. Neither price is calibrated
to a device.

For a fixed acquisition price, a scheduling clock is represented
by its largest base time for each possible count of priced
notices on a dependency path. The observation cost enters as
that count times the notice price. For each fixed tile-mode
and lifetime sequence this yields an exact maximum integer
notice price at which it beats the whole-tile reference.
Taking the maximum across valid sequences gives the budget
for the policy class. The independent audit instantiates
ordinary numeric dependency graphs at the boundary, replays
the optimal witness, and exhausts alternatives at the next
integer notice price.

## Results

The preceding free-refinement optimum improves on the reference
in 33 of 96 settings. The remaining 63 cannot improve under
these nonnegative prices because the finest free lifetime
layout already admits every feasible less-refined schedule.
Each column below counts a strict improvement out of the
33 candidates. The last column counts cases where selective
control has a strictly higher maximum notice price.

| Extra reservation slots | Uniform survives notice = 1 | Selective survives notice = 1 | Uniform survives notice = 2 | Selective survives notice = 2 | Selective raises maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 8 | 7 | 8 | 5 |
| 1 | 8 | 8 | 7 | 8 | 5 |
| 2 | 6 | 6 | 5 | 6 | 5 |
| 4 | 5 | 6 | 4 | 6 | 5 |

At 11,264 bytes in the positive-filter SANA/16 cohort, the
whole-tile reference completes at 390 slots. With four
additional reservation slots, uniform refinement only beats it
at zero notice cost. Refining only the third direct tile in the
chosen mixed sequence tolerates a 54-slot notice price. The
selective witness has a completion envelope given by the
maximum of 382, 273 plus one notice price, 248 plus twice that
price, and 227 plus three times it. This gives completion 389
at price 54, and 392 at 55. Extra service can overlap other
bottlenecks. The optimal schedule for the maximum admissible
price can differ from the schedule fastest at zero price.

The audit checks 132 exact boundary pairs and both sides of
each retained witness. These results quantify sensitivity to
specified serialized overheads. They do not measure physical
allocation delay, receiver energy, or numerical behavior beyond
the frozen ReLU contract.

The [verification record](index.json) binds frozen source and retained
records to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49744460469).
