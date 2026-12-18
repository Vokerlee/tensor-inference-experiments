# Allocation loss and prefix feasibility at a finite SANA receiver

Protocol fixed before the new hosted replay. At the same two BF16 roundings,
error budget and codebook menu, separate feasibility of every prefix from
the inability to plan using unknown future options. Recompute the exact
minimum total bytes with and without a prefix constraint. Test a causal
price rule and a preferred fixed format with strict fallback. Choose their
parameters on other whole calls before evaluating the held-out call.
The causal rule assumes exact current-panel errors. Use the result to
estimate the headroom for scheduling, without implying those errors are
available at zero hardware cost.

Prediction. Some of the offline gap survives the prefix constraint.
A modest charge for using the error budget should recover part of that
gap at 1/256 but can lose against the greedy policy if early savings
are easily accessible and future savings are weak. If prefix feasibility
explains the entire gap, focus on earlier reliable credit or backing
storage. If a substantial scheduling gap remains, test a practical
allocation mechanism before building a more elaborate numerical observer.

Follow-up predeclared after the first successful result. Because the prefix
cap explains most of the gap at 1/256, expose an exact full-row reference norm
to the causal selector before the first panel. Also test its lower power-of-two
rounding as a one-number control. The packet candidate errors remain visible
only at arrival. Select prices on other calls as before. Neither reference
signal is assumed free or available early in the captured implementation.

## Results

All routes use the prior finite gate-and-add reference, menu and
archived original signals. The exact prefix optimum removes the
future-information restriction for format choices while retaining the
constraint at each prefix. The final optimum removes that constraint.
The earlier norm routes instead receive one conservative initial credit
and retain the same per-arrival candidate availability. Spend against
the maximum of the independently valid initial and current-prefix
credits. Do not add them, which would double-count part of the row.

| Control | Bytes at 1/128 | Bytes at 1/256 |
|---|---:|---:|
| Fixed exact BF16 | 2,064,384 | 2,064,384 |
| Exact errors, greedy prefix | 984,428 | 1,184,840 |
| Fixed preferred width with exact fallback, selected on other calls | 1,053,612 | 1,198,134 |
| Price selected on other calls, earned prefix credit only | 984,428 | 1,184,840 |
| Exact minimum under prefix constraints | 978,858 | 1,183,196 |
| Exact minimum under final constraint alone | 958,908 | 1,056,350 |
| Full initial reference credit, zero price | 989,280 | 1,076,610 |
| Full initial credit and price selected on other calls | 976,680 | 1,067,208 |
| Dyadic lower initial credit and price selected on other calls | 969,796 | 1,061,836 |

All retained choices satisfy their declared budget. At 1/256 the
prefix constraint explains 126,846 of the 128,490 B gap to the exact
offline final allocation. Better scheduling within that constraint
can gain at most another 1,644 B under these conditions. Holding one
call out selects zero error price and INT8 as the preferred fixed width
in every fold when only earned credit is available. The final row of
the table also selects zero price in each fold. At 1/256 its initial
lower credit recovers 123,004 B of the 128,490 B difference and improves
622 of 896 rows, with 14 regressions. The coarse lower credit can
outperform full credit with this greedy policy. For all algorithms
with the option to ignore excess information, full credit includes
the coarse policy as a special case. This is a property of the
tested selector, not superiority of a weaker observation.

The benefit isolates early access to a reference-derived credit
before original representation commitment. The experiment does not
show that the credit can be delivered early in the native graph.
It also assumes exact finite error for each current option, which
has separate arithmetic and information costs. These byte totals
are not live peak, measured traffic or speed. The next comparison
should show how much credit is obtainable at matrix ingress or
from a legal change in panel order, where the source, weights and
skip are actually available.

## Reproduction

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50305993115)
checks all 896 rows at both tolerances, including prior agreement,
exact byte-allocation dynamic programs and held-call selection.
The prefix-only run also passed. An initial run detected a copied
digest error, and the first early-credit run produced the same
numeric summaries but exceeded the uncompressed log-payload limit.
The final run stores deterministic compressed JSON inside the
log capsule. No fresh model call was made. Use PYTHONPATH=scripts
with this directory's replay.py and an --output path ending in
.json.gz. Restore the job log with scripts/research_log_archive.py.
