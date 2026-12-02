# Conditional value of a frozen routing policy

`probe_routing_value.py` tests whether a policy chooses useful regions beyond
its per-operator number of choices. It uses previously audited, frozen local
error labels. The counterfactual randomly reassigns the same number of candidate
regions within each operator. Constant per-region dense work within a stratum
makes nominal dense work match; actual zero-gated work, traffic, observer cost
and target energy are separate quantities.

The inherited paired-observer grid has 60 settings. Optionally add the existing
integer-observer campaign: the current CPU Torch expression aggregates its saved
FP32 plane energies before choosing masks at five fixed margins. For the two
existing integer formats, this adds ten settings. No receiving product,
activation calibration or changed full-network trajectory executes here. True
errors evaluate masks and an offline same-count best assignment; they are never
inputs to the observer's choices.

Restore the appropriate
[paired-observer parent](../reports/statistics/2026-12-02-sana-discovery-paired-error-observer)
and [integer-observer parent](../reports/statistics/2026-12-02-sana-discovery-integer-observer-gating),
including their previously published audit summaries. Use a committed clean
checkout and the pinned experiments environment. Parent report/container hashes
and successful audit bindings must match. For example:

```sh
.venv/bin/python scripts/probe_routing_value.py \
    --campaign results/sana-discovery-paired-error-observer-20261202 \
    --parent-audit reports/statistics/2026-12-02-sana-discovery-paired-error-observer/audit/summary.json \
    --integer-campaign results/sana-discovery-integer-observer-gating-20261202 \
    --integer-audit reports/statistics/2026-12-02-sana-discovery-integer-observer-gating/audit/summary.json \
    --trials 4096 --seed 7462 \
    --output results/sana-routing-value-trial
```

Omit both integer arguments for only the inherited grid. The seed of each
setting is bound to its label, so adding a later setting does not change earlier
draws. `arrays.npz` retains parent labels/masks, stratum boundaries, all tested
masks and every sampled total error. Integer cases also retain the current CPU
region estimates. `report.json` retains per-operator choice counts, exact
conditional moments, offline best same-count errors, actual errors and nominal
dense work. All settings are preserved, including weak or degenerate ones.

For increments `d = candidate_error - baseline_error`, a stratum with `n`
regions and `k` choices has expected increment `k*mean(d)`. Its variance is
`k*(n-k)/(n*(n-1))*sum((d-mean(d))**2)` for `n>1`, otherwise zero. The primary
comparison is the saved policy's error against that exact conditional
expectation. An empirical count of zero among 4096 better-or-equal draws is not
zero probability or a population significance result. Settings and source inputs
have already been reused; they are not a pristine holdout.

Run the independent NumPy auditor against the same dependencies:

```sh
python3 scripts/report_routing_value.py \
    --campaign results/sana-routing-value-trial \
    --parent results/sana-discovery-paired-error-observer-20261202 \
    --parent-audit reports/statistics/2026-12-02-sana-discovery-paired-error-observer/audit/summary.json \
    --integer-campaign results/sana-discovery-integer-observer-gating-20261202 \
    --integer-audit reports/statistics/2026-12-02-sana-discovery-integer-observer-gating/audit/summary.json \
    --output results/sana-routing-value-audit
```

The auditor imports neither Torch nor the producer's input, policy or statistics
implementation. It binds saved labels and source arrays, checks current integer
masks against saved estimates, and bounds FP32 plane aggregation using FP64
arithmetic. It independently computes variance from pairwise differences and
replays every random assignment using a full sort instead of partial partition.
A scale-dependent FP64 allowance handles subtraction of nearly equal large error
sums; it does not turn a roundoff-size difference into useful policy gain.

Existing parent audits bind local error labels and integer states. This auditor
does not regenerate their receiving products or weight-factor preparation.
Neither local error advantage, conditional moments nor CPU aggregation proves
full-model quality, hardware timing, memory feasibility or energy savings.
