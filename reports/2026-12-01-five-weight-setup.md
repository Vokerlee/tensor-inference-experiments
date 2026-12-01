# Five-product setup versus saved interface capacity

The complete tap-major A8/W7 outputs remain unchanged. This separate schedule
study charges a full additional INT8 K256/N128 shared-weight matrix for each
paired-output M tile/K/N, including tiles that never select the fast path.
It assumes no weight reuse between M tiles. Native singleton tails load no
additional matrix. These are interface capacity counts, not measured traffic.

| M rows per setup | Extra RHS capacity, MB | Saved LHS capacity minus extra RHS, MB: bear / vtest |
|---:|---:|---:|
| 128 | 5284.823 | -2744.631 / -3143.253 |
| 256 | 2642.412 | -102.220 / -500.841 |
| 512 | 1321.206 | 1218.986 / 820.364 |
| 1024 | 660.603 | 1879.589 / 1480.967 |

Decimal MB are used. M changes this loading scenario, not the per-row
quantization or measured issued vector counts. Fixed-size K/N processing
does not restrict the streamed M dimension to128 rows.

At M1024, saved LHS capacities are2540.192MB and2141.570MB. Charging only
these two paths, RHS energy per byte could be at most3.845 or3.242 times
LHS energy per byte before this particular byte saving vanishes. This is
not a total-energy bound: input transforms, range/equality scans, weight
setup latency, compaction, extra output reconstruction and bank/port effects
remain unpriced. FP32 partial-output capacity is listed only for a schedule
that emits128 scalars after every issued vector; actual cadence is unknown.

A runtime block-level guard can compare aggregate saved vectors with an
ISA cost hint before loading the extra sum plane. That mechanism is not
implemented or validated by this scenario. Existing weight residency could
reduce the charged loads; a constrained banked feeder could add other costs.
Neither CUDA timing nor the photonic core frequency establishes the result.

[Scenarios](2026-12-01-five-weight-setup-scenarios.csv),
[assumptions](2026-12-01-five-weight-setup-summary.json),
[bear evidence](statistics/2026-12-01-wan-bear-five),
[vtest evidence](statistics/2026-12-01-wan-vtest-five).

```sh
.venv/bin/python scripts/report_five_setup.py \
    --archive reports/statistics/2026-12-01-wan-bear-five \
    --archive reports/statistics/2026-12-01-wan-vtest-five \
    --output results/five-setup-recheck
```
