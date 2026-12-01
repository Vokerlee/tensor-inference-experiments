# Header-only precision controller: vtest

Nine complete Wan2.2 VAE replays test a common A7 grid selected only from
range headers, source activity and prepared weight eligibility. Spread0/1/2
bounds active source exponent differences. The runtime rule neither scans
candidate transformed values nor computes a candidate GEMM to choose A7.
The numerical oracle checks representability after selection.

| Maximum spread | Source / execution | PSNR vs native BF16, dB | Issued partial vectors |
|---|---|---:|---:|
| 0 | cells8 / auto | 44.102488 | 117,732,193 |
| 0 | continuation9 / auto | 44.545589 | 117,724,559 |
| 0 | continuation9 / direct | 44.545589 | 125,496,432 |
| 1 | cells8 / auto | 42.791816 | 108,142,850 |
| 1 | continuation9 / auto | 43.351809 | 108,142,599 |
| 1 | continuation9 / direct | 43.351809 | 125,496,432 |
| 2 | cells8 / auto | 42.443220 | 104,723,643 |
| 2 | continuation9 / auto | 42.959575 | 104,726,249 |
| 2 | continuation9 / direct | 42.959575 | 125,496,432 |

For every continuation9 policy, automatic and selected-direct complete raw
and image arrays are byte-identical; their aggregate precision counters
also agree. This checks exact arithmetic after precision selection, not
identity with native inference. Individual complete controller masks were
not archived. Plain8 changes rounding and has separately measured outputs.

Cheaper header-only decisions trade quality for matrix work. Larger spread
saves more issued vectors but reduces reconstruction PSNR on this input.
No range choice is justified by PSNR alone or claimed to preserve perceptual
video quality. There is no offline activation calibration. Source9 payload
is974,217,654B versus866,533,470B for plain8, over861,473,472 supplied source
values. Recoding counts include N-window reuse behavior in this reference.
Numerical source5a4a26a8 is retained by remote snapshot
`snapshot/wan-header-source-controller-2026-12-01`.

## Reproducible evidence

[Reports and complete arrays/logs](statistics/2026-12-01-wan-vtest-header-source),
[cases](2026-12-01-wan-vtest-header-source-cases.csv), [byte contrasts](2026-12-01-wan-vtest-header-source-contrasts.csv),
[per-call geometry ledger](2026-12-01-wan-vtest-header-source-layers.csv), [audit](2026-12-01-wan-vtest-header-source-summary.json).
All indexed archive objects were hash-verified and restored into a fresh
directory before the independent array, geometry and source-provenance audit.

```sh
.venv/bin/python scripts/report_temporal_paths.py \
    --archive reports/statistics/2026-12-01-wan-vtest-header-source \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --output results/2026-12-01-wan-vtest-header-source-recheck
```

Proposed INT8 K256/N128 is distinct from the existing FP8 mode. Source format
counts describe one padded native-call source, not a persistent graph cache.
Raw BF16 vector/skip users remain in the Torch reference. Extra prepared
weights, setup, source transforms, output fan-out, bank conflicts and ports
remain unpriced. No CUDA time is interpreted as accelerator cycles or energy.
