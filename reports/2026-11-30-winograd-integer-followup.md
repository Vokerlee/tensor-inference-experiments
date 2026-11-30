# Integer Winograd: four-input follow-up

Exploratory, 2026-11-30. [Complete evidence](statistics/2026-11-30-winograd-integer-followup/README.md)
and [audited tables](2026-11-30-winograd-integer-followup/cases.csv) retain all
completed cases and the interrupted first series. These are four reused latent
inputs, not a new generation-quality benchmark.

All changed cases replace 24 SANA decoder convolutions per input using F2,
one final K256 INT8 scale and the same prepared transform-weight contract.
Spatial source quantization here is window-local; overlapping windows are
encoded repeatedly. This is distinct from a reusable producer-grid encoding.

| Activation encoding | Image PSNR, dB | Relative image MSE |
|---|---:|---:|
| Post-transform INT8 | 40.1139 | 0.00035923 |
| Spatial INT8, group256 | 38.7000 | 0.00049747 |
| Spatial INT8, group32 | 39.2835 | 0.00043492 |
| Spatial INT4, group32; final INT8 | 24.5504 | 0.01293375 |

Finer source groups recover part of the discrepancy introduced by coarse
spatial INT8. They still underperform the post-transform control. Spatial
INT4 has substantially larger error and no reduction in the final INT8
primitive count: all four policies issue 249,692,160 partial vectors over
four inputs. It remains a weak numerical variant in this configuration.

Full raw outputs, clipped outputs, per-input metrics, layer statistics,
metadata counts and conditional packing estimates are archived. PSNR is
relative to unchanged decoder output, not FID or user-rated generation
quality. The proposed K256 integer arithmetic and logical bytes establish
neither target hardware throughput nor energy savings.
