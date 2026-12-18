# Finite accuracy and finite retention at a centered receiver

Protocol fixed before replay. Take the prior SANA rows and declared
centered unit-norm counterfactual. Keep all completed panels until the
last panel and allow only immutable whole-packet spill. Compare exact
no-spill feasibility under the prefix certificate, the original
minimum-payload greedy assignment with causal largest-first spilling,
and offline minimum spill from the same modes, certificate, order and
capacity. Use native and fixed panel-3-first orders, both under a local
1.5 or 2 KiB cap and out-of-place encoding. The raw panel serves as
the exact fallback in-place at its final address or can be held as
an immutable raw record. If compressed, the old raw panel and encoded
destination briefly coexist. The modeled arena excludes the pool for
receiving spilled data and the final normalized output. Charge spill
traffic in both directions. No replay or early output during the first
pass is allowed, and no extra source copy is available.

Forecast. Choosing a compact code alone cannot guarantee a
2 KiB fit. The exact feasibility result will distinguish bad choices
from an infeasible menu. If knowing future records does not reduce spill
much, no offline storage planner is justified. If static early priority
helps traffic, check whether it helps under deadlines and against raw.

Additional causal control. When space is needed, choose from currently
committed packets the subset with the least total bytes that frees enough
space, using only present sizes. Tie by number and then fixed packet order.
Compare with largest-first and with the exact offline bound. This tests
whether over-eviction, as opposed to late format and demand information,
explains the traffic.

## Results

All four cases used 896 archived SANA rows and the same prefix certificate
at relative tolerance 1/256 per row. Panel numbers start at zero. The
eviction policies share the format choices of the causal greedy policy.
The offline optimum jointly chooses formats and eviction with full
knowledge of the same menu and certified prefix budgets.

| Order | Local cap | Rows fitting greedy / offline | Largest-first traffic, B | Minimum-subset traffic, B | Offline traffic, B | Fixed BF16 minimum traffic, B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1,536 B | 1 / 21 | 883,200 | 799,852 | 565,456 | 1,376,256 |
| Panel 3 first | 1,536 B | 182 / 780 | 479,232 | 321,436 | 80,124 | 1,376,256 |
| Native | 2,048 B | 796 / 856 | 56,832 | 35,524 | 10,652 | 458,752 |
| Panel 3 first | 2,048 B | 837 / 861 | 33,792 | 21,776 | 9,352 | 458,752 |

The best causal traffic at 1.5 KiB with panel 3 first is about four
times the offline minimum. This measures the combined effect of future
information and joint format and retention selection. The minimum-subset
policy reduced total traffic in all four cases, but incurred more than
largest-first on 75 rows in the panel-3-first 1.5 KiB case and on 546
native-order rows at the same cap. Minimizing the current eviction
can leave a different set of packet sizes for the next shortage. The
fixed raw BF16 path has zero encoding discrepancy in this model and
uses the same capacity and output deadline. Its roundtrip traffic is
`2 * 256 * max(0, 9 - floor(capacity / 256))` bytes per row.

The receiver is a counterfactual defined by centering the whole row and
dividing by its Euclidean norm. Neither its modeled output nor the row
certificate provides a final network error guarantee. The comparison
charges both legs of transfer, but capacity is priced only through the
first pass. A refill slot, output traffic, bandwidth contention and
cycle costs require a separate schedule. The offline result is exact
only within these assumptions and the specified candidate menu.

## Reproduction

From the repository root with Python 3 and the versioned inputs present:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-sana-cap-aware-retention/replay.py --output /tmp/sana-cap-aware.json.gz
```

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50310072831)
includes hand checks and all four comparisons. The first hand test
incorrectly rejected a case where raw BF16 could alias the existing
input. The corrected test independently checks both the exact raw
fallback and the no-fallback case. The archived replay completed
successfully with both eviction controls. [Evidence](evidence.zip) contains
per-row decisions and totals, and the [log](hosted-log.json.gz) preserves
run provenance.
