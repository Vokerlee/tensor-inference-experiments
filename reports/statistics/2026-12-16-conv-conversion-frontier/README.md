# Minimum conversions near the matrix-issue optimum

This experiment holds the certified [joint precision and
residence model](../2026-12-16-conv-joint-mask-residence) fixed
on 64 INT8 direct convolution cases at ordinary ReLU tolerance
1/64. Captured SANA/LTX activations, synthetic original filters,
32-lane signed coefficient intervals, exact arithmetic,
site-major copy order and first-use acquisition remain the same.
For each case use the previous common capacity.

The archived independent optimum maximizes narrow copies but
chooses one representative mask. Different masks with that same
issue count can have different converter work. We find the
minimum conversions over every feeder-feasible, receiver-certified
mask meeting each issue threshold. The thresholds allow zero,
one or two additional issues per case relative to the independent
numerical optimum. Ties at the minimum conversion count can use
any feasible issue count within the threshold.

The optimizer builds the local feasible copy families, limits
the deficit in each window and joins the four lists. The count
of active sources lower-bounds the conversion work of partial
assignments. A complete mask uses exact interval retention at the
declared capacity. The independent audit reconstructs the
numerical constraints, certifies feasibility of each chosen
mask, and excludes any mask meeting the same issue target with
one fewer conversion.

## Results

| Additional issues allowed per case | Total issues of the certified witnesses | Total minimum conversions | Cases at or below shared conversion budget |
| --- | ---: | ---: | ---: |
| 0 | 3,660 | 507 | 43 / 64 |
| 1 | 3,708 | 458 | 47 / 64 |
| 2 | 3,755 | 411 | 48 / 64 |

The previously archived representative masks needed 520
conversions at 3,660 issues. Exact tie optimization at the same
issue count saves 13 calls in seven cases. The largest tie
improvement is the positive-filter LTX case
`["LTX-256/9", 0, 1, 2, 2, 0, 256]` at 2,318 bytes of
persistent capacity. It retains all 30 narrow copies and
reduces conversions from 15 to 11. The one- and two-issue
targets improve on the representative masks in 48 cases each.
At two additional issues allowed per case, 30 cases use fewer
conversions than the shared-source reference. These counts
compare per-case targets and masks. They do not claim a
globally budgeted multicase optimum.

The exact frontier differs from the issue-maximizing problem
at the shared conversion cap. Both describe the same fixed
residency and receiver constraints. A practical decision can
price array issues, converter work and storage after adding
actual feeder ports, transient state, service clocks and
causal availability of observations. None of those costs is
inferred from the hosted runtime, and no energy is measured.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49729094557)
verified all 192 minimal-conversion targets. The
[archive index](index.json) pins inputs, exact masks and log
provenance.
