# Header-only precision controller: bear

Nine complete Wan2.2 VAE replays test a common A7 grid selected only from
range headers, source activity and prepared weight eligibility. Spread0/1/2
bounds active source exponent differences. The runtime rule neither scans
candidate transformed values nor computes a candidate GEMM to choose A7.
The numerical oracle checks representability after selection.

| Maximum spread | Source / execution | PSNR vs native BF16, dB | Issued partial vectors |
|---|---|---:|---:|
| 0 | cells8 / auto | 47.040009 | 117,428,117 |
| 0 | continuation9 / auto | 47.587758 | 117,432,702 |
| 0 | continuation9 / direct | 47.587758 | 125,496,432 |
| 1 | cells8 / auto | 44.991057 | 106,805,446 |
| 1 | continuation9 / auto | 45.517675 | 106,806,845 |
| 1 | continuation9 / direct | 45.517675 | 125,496,432 |
| 2 | cells8 / auto | 44.579681 | 104,200,480 |
| 2 | continuation9 / auto | 45.062834 | 104,198,629 |
| 2 | continuation9 / direct | 45.062834 | 125,496,432 |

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

[Reports and complete arrays/logs](statistics/2026-12-01-wan-bear-header-source),
[cases](2026-12-01-wan-bear-header-source-cases.csv), [byte contrasts](2026-12-01-wan-bear-header-source-contrasts.csv),
[per-call geometry ledger](2026-12-01-wan-bear-header-source-layers.csv), [audit](2026-12-01-wan-bear-header-source-summary.json).
All indexed archive objects were hash-verified and restored into a fresh
directory before the independent array, geometry and source-provenance audit.

```sh
.venv/bin/python scripts/report_temporal_paths.py \
    --archive reports/statistics/2026-12-01-wan-bear-header-source \
    --capture-archive reports/statistics/2026-12-01-wan-temporal-controls \
    --output results/2026-12-01-wan-bear-header-source-recheck
```

Proposed INT8 K256/N128 is distinct from the existing FP8 mode. Source format
counts describe one padded native-call source, not a persistent graph cache.
Raw BF16 vector/skip users remain in the Torch reference. Extra prepared
weights, setup, source transforms, output fan-out, bank conflicts and ports
remain unpriced. No CUDA time is interpreted as accelerator cycles or energy.
