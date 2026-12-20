# Position-dependent precision under overlapping LTX readers

The [connected LTX replay](../2026-12-20-ltx-silu-conv-precision-transfer/README.md)
found that a single fixed mask could not satisfy both SiLU and the
following convolution at 1,536 B on the 256 capture. This comparison
asks whether the compiler can use coordinates to recover that capacity.

## Static menu

Use the same two decoder cuts, N128 output panels, bounded checkpoint
ranges, repeated temporal edges, and wide reference. Keep the SiLU
absolute RMS allowance of 1/32 and convolution relative RMS allowance
of 1/256. Retain the original inverse statistic and the exact last
activation panel. The ledger still uses 32 B transactions, a
32-tick arrival gap and the original fixed-format service.

Partition the activation field in two at the midpoint of time,
height or width. The coordinate determines the format program
before any values arrive. No per-row mask tag or online observation
is charged in this test. Each half gets one mask from the original
16,384, screened against the local numerical and physical limits
at every source site in that half. Enumerate all remaining pairs
and keep one representation per source site for every overlapping
output. Repeated temporal padding uses that same representation.
The sums of the two regions' linear contributions are checked
before the BF16 output rounding. Test the tightest eight output
sites first using a rounding guard, then every output site for
the surviving pairs. Resolve a rounding ambiguity by direct
convolution, and directly re-execute each selected pair.

Choose by worst row ticks followed by peak bytes. Freeze each
winning pair at 128 and apply the same midpoint rule and masks at
256. The search directly on 256 is a retrospective comparator.
Also give an ordinary one-mask plan a 1,664 B budget and select
the best fixed schedule at each cut and resolution. A source
site owns the same reconstructed values in both controls.

## Static results

| Cut and resolution | Time split | Height split | Width split | Single mask at 1,664 B |
| --- | ---: | ---: | ---: | ---: |
| Convolution, 128 | 1,115 | 1,666 | 1,658 | 292 |
| Convolution, 256 | 6 | 0 | 0 | 38 |
| Residual, 128 | 803 | 734 | 698 | 287 |
| Residual, 256 | 0 | 0 | 0 | 16 |

Entries count feasible mask pairs or single masks in the named
menu. A two-plane schedule on the 256 convolution cut uses 1,536 B
and 395 model ticks at the retention boundary. Every winning
128 pair fails the corresponding 256 test. At 1,664 B the fastest
retrospective single mask takes 388 ticks at both cuts and
resolutions. This gives a concrete static tradeoff. Temporal
coordinates allow a smaller buffer on one capture only after
the masks are selected there. The additional 128 B recovers
capacity and time for both cuts in this static menu.

## Offline per-site control

Give an optimistic selector the full set of overlapping outputs.
Each source has one mask for all its readers. Keep the 1,536 B
budget and the 397-tick target of the prior minimum-capacity fixed
comparison. Charge a separate 32 B line for the mask and one
tick each for selection, writing the line and reading it. This
models metadata service and a conditional decision cost with
an existing per-row reservation. It grants the information itself
for free. Start from the old frozen mask and from the best
enlarged fixed mask, projected into each site's individually
feasible mask set. Allow twelve coordinate sweeps. Each trial
checks the affected receiver outputs and prioritizes fewer
violations, then less excess error. Use a direct convolution to
verify the best complete assignment. A failed search does not
prove that every per-site policy fails.

The offline search finds a verified witness at 1,536 B and 394
model ticks on both 256 cuts including the charged line and
three ticks. The maximum relative convolution errors are 0.3523%
after convolution and 0.3860% after the residual. Both are below
the 1/256 limit. The result gives a capacity opportunity of up
to 128 B relative to the 1,664 B control. That control remains
six ticks faster at the modeled retention boundary. Recovering
the oracle decision without seeing future inputs remains open.
The error measurements cover one N128 receiver panel per cut
on the same original media. These are local model timings.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/ltx_spatial_precision_masks.py --output result.json
```

[Results](result.json) preserve the fixed and per-site witnesses,
held-out failures and input provenance. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50618596090)
used source snapshot `snapshot/ltx-spatial-precision-masks-20261220`.
