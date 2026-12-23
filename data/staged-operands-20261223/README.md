# Checks before adding a result-to-operand bypass

The [earlier storage model](../../reports/2026-12-09-glu-storage-residency.md)
specifies the G64 codes and the [halo calendar](../../reports/statistics/2026-12-20-glu-halo-ports/README.md)
specifies two 256-byte banks and 128 weight-program beats. Keep these
layouts and count full lines. Use no new model or timing measurement.

## Predictions and failure rule

1. An independent enumerator of individual legal matrix updates will
   exactly match the integer programming-count formula, including
   infeasible budgets. Check every input and sum capacity in small
   panels with two to four rows, two to three output blocks, two to
   four K positions and at most eight row-output pairs. Include the
   3 by 3 by 2 case. A single disagreement rejects the formula in
   this domain. Do not select shapes based on outcomes.
2. With two ARG banks and two early reads, an ordinary buffered move
   can reproduce every operand deadline of a direct return path.
   Check all words of length zero through eight over idle, ARG bank
   zero, ARG bank one and RES read. Test both starting bank colors
   and all 612 streams of the fixed SANA placement. A single missed
   deadline, bank collision, overwritten record or hidden slot
   invalidates the construction. No retry by increasing the budget.
3. Late disclosure and single-bank saturation can make direct access
   strictly better. Validate a minimal witness for each. If a legal
   staged placement covers the witnesses, discard the claimed contrast.

The mathematical controls and the SANA allocation are development
inputs. These are falsification checks of the abstractions. Accepting
the checks cannot establish a measured speedup or a quality result.
Freeze this record and the program before executing the checks.
