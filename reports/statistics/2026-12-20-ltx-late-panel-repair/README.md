# Late exact panel repair for a frozen LTX stencil table

The [stencil-table replay](../2026-12-20-ltx-stencil-precision-table/README.md)
freezes one fixed-length format mask per outgoing stencil class on
LTX 128 and tests it on LTX 256. At 1,504 B it fits physically but
misses some convolution tolerances on both cuts. A table fitted on
256 fits at the same cap and passes the held receivers retrospectively.
Check whether a late exact-panel repair is physically plausible before
adding an observer or paying for an extra matrix operation.

## Controls and resource contract

Reuse the frozen table, the hindsight table in exactly the same format
menu, and the published 1,664 B fixed control. Keep the saved norm,
finite BF16 SiLU, replicated temporal tap incidence, zero padding and
N128 convolution receivers. Re-execute both 1,504 B tables on the held
captures at the original 1/32 SiLU and 1/256 row-relative convolution
limits. For the late option, give the repair procedure the identities of
all failing receivers and access to the exact original values without
charging for discovering failures. A repair restores an entire narrowed
128-value panel to its matched BF16 receiver input. Its projection can
change only the outputs that read that source. Enumerate the least
number of panels that cover every initially failing receiver without
assuming any useful sign or magnitude. Then directly re-execute the
whole convolution after restoring every implicated panel. A coverage
floor is necessary for this repair operation. It does not show that the
minimum-size cover meets the numerical contract.

Give every late repair a free decision, free addressing and no linkage
charge beyond reading 256 B for each restored panel at 32 B/tick. This
is a service bound for a full-panel BF16 retrieve interface. It does not
apply to alternative lossless residual encodings or to a source that is
still live and available through a separate port. A dedicated exact
shadow reserved throughout the original 1,504 B calendar would require
at least 256 B of extra memory even for one panel. This check compares
that shadow and full-panel readback without assuming disjoint physical
lives or arbitrary reuse of the existing arena. It does not model a
full-field cycle count by summing unrelated local latencies.

## Results

| Held 256 cut | Failing frozen outputs out of 128 | Panels implicated in those outputs | Necessary panel count | Failures after all implicated panels restored |
| --- | ---: | ---: | ---: | ---: |
| Matrix → SiLU | 4 | 312 across 52 sources | 2 | 0 |
| Residual → SiLU | 3 | 192 across 32 sources | 2 | 0 |

Both frozen tables occupy 1,504 B and take 392 model ticks on their
retention path, with no violations at SiLU. Both hindsight tables meet
the entire archived quality contract at the same cap and modeled time.
The 1,664 B static control meets it in 388 ticks. Its capacity advantage
over the proposed repair shadow is 96 B: even a one-panel slot reserved
throughout the original timeline raises the peak to 1,760 B. That slot
is a storage comparison, not a fully feasible repair witness. The cover
floor requires two restored panels on each cut and therefore at least
512 B or 16 link service ticks on an external full-panel retrieve path.
Only serialized service should be added directly to latency. The
experiment does not give a feasible placement or overlap schedule
for those reads at 1,504 B.

The capture supports narrowing with the right mask, and also supports
exact reconstruction when the implicated original panels are available.
It gives no route by which the frozen table and a dedicated full-panel
shadow meet the 1,504 B target. Reopening the interface requires an
exact source that is already retained, a shorter representational
shadow, or early information that chooses the right mask before release.
The two cuts share source media and timestep. This experiment provides
no independent evidence that a learned mask or early observer transfers.

## Reproduction

[Recorded results](result.json) from
[hosted CPU run 50681464088](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50681464088).
Tested source snapshot `snapshot/ltx-late-panel-repair-20261220`.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_late_panel_repair.py --output /tmp/result.json
```
