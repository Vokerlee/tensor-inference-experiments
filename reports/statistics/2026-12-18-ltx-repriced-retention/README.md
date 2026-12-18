# Credit from committed SiLU activation panels

Frozen comparison. Test whether a table of future reductions in a certified
error charge is worth storing after the original activation has been discarded.
Compare the existing immediate policy, full per-lane recomputation with
unlimited retained information, and bounded counters on a grid anchored at the
first available energy. The full-information recomputation is a diagnostic
control, not an optimal encoder. Forecast that the compact table can sometimes
reduce payload but will only be useful if it also reduces paid peak memory.
Compare against an ordinary exact BF16 row and the existing per-row immediate
decisions. Use the same functions, panel boundaries and post-SiLU RMS 1/32.

## Accounting and result

The fixed table contains 12 unsigned 32-bit counters, 48 bytes.
For each lane, the charge drops by the squared derivative-bound
difference times the squared reconstruction residual and affine
gain. Round trigger energies upward onto the first-panel-anchored
grid, round decreases downward and positive charges upward.
All choices immediately discard the input panel. The exact
repricing control recomputes accumulated charges by revisiting the
stored source terms at every arrival, with no price charged for
that diagnostic access. It follows the same greedy candidate order.

| Fixture | Exact repricing payload wins | Finite-counter payload wins | Finite-counter paid peak wins | Lane threshold updates |
|---|---:|---:|---:|---:|
| Identity | 0/320 | 0/320 | 0/320 | 20,408 |
| Negative shift | 0/320 | 0/320 | 0/320 | 30,014 |
| Channel pattern | 4/320 | 3/320 | 3/320 | 8,512 |

None of the compared routes regressed in payload on this archive.
The compact path saved a total of 381 bytes in peak and final
payload, compared with 508 bytes for the exact repricing control.
It triggered 58,934 lane threshold contributions and 4,223
nonzero bucket consumptions across the 960 cases.
The memory model includes the incoming raw panel, prior records
and 48 extra counter bytes. The counter table can be retired
before receiving the final exact panel. It assumes in-place
conversion and that grid and precision parameters can be derived
from available scalars. Pipeline costs, their representation,
bank padding and independent row overlap are not charged.
Ordinary exact BF16 storage is 2,048 bytes per row including the last
panel, before common statistics. The immediate certified policy
already fits below that on all rows.

Under the modeled tolerance and tested candidate menu,
repricing past residuals rarely changes the decision even when
their original per-lane information is available. The final
payload is not an upper bound on gains from a different menu
or different allocation of the error budget. The counters
should not be implemented just for this receiver configuration.
A useful reopening would show substantial exact repricing wins
before adding hardware and compare with the best immediate policy.

## Reproduction and limits

[Bounded hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50303777028)
matches all 960 prior immediate format and peak records. In each
representation it separately evaluates observed post-SiLU RMS
and checks the live counter charge against full per-lane evaluation
for its own preceding choices. Use CPython with the parent LTX
archive paths present and set PYTHONPATH to scripts. Run this
directory's replay.py with --output and a fresh path. Restore the
job log with scripts/research_log_archive.py using the included
evidence.zip. The captured convolution values are real LTX data.
RMS, fixed affine fixtures and SiLU are modeled, without actual
modulation or downstream task validation.
