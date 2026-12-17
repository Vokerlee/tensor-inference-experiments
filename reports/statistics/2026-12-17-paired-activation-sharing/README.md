# Shared paired rounding across two full output panels

The frozen Wan coefficient archives contain 256 output lanes.
This replay uses both consecutive N128 panels of three temporal
convolutions and two captured input rows per convolution.
Implicit im2col and temporal Winograd provide matched mathematical
references, with route-specific prepared weights and activation
packets. Four activation code formats give 48 cases. RMSNorm
over all 256 outputs is imposed as a diagnostic receiver.

The modes use nearest rounding, one common metric compiled across
both panels, one of the two panel-specific metrics shared across
both, or separate encodings derived from each panel's weights.
Every paired metric is weight-only and uses the same eight-lane
routing windows. Each panel receives its own upper multiplier.
Adding the two squared error bounds encloses the output
concatenation before the shared normalization. The common metric
uses one activation payload, while independently rounded
panels need separate payloads if their codes disagree.

| Route and format | Median squared-error ratio, shared | Independent | Median squared bound ratio, shared | Independent |
|---|---:|---:|---:|---:|
| im2col E2M1 | 0.940 | 0.958 | 0.937 | 0.910 |
| im2col E4M3FN | 0.876 | 0.905 | 0.932 | 0.903 |
| im2col INT4 | 1.009 | 1.015 | 0.941 | 0.912 |
| Winograd E2M1 | 0.900 | 1.022 | 0.940 | 0.907 |
| Winograd E4M3FN | 0.992 | 0.959 | 0.938 | 0.901 |
| Winograd INT4 | 1.059 | 1.108 | 0.942 | 0.911 |

All ratios are relative to the same nearest-rounding baseline;
a median uses six observations per row. The separately rounded
encodings disagree in all 48 cases. For E4M3FN they disagree
on 2,837 of 55,296 im2col source codes and 1,333 of 41,472
Winograd source codes across the six inputs. The common
encoding therefore avoids a representation fork in this
packing model, at the price of a looser prepared radius.
Independent optimization does not ensure smaller realized
error. Neither common nor independent encodings supply any
certified normalized admissions at the tested thresholds.
At 1/16, shared Winograd INT8 has four realized passes versus
five for nearest rounding and for separate encodings.

Both routes must still serve the same number of matrix panels.
The saved encoding may change operand reuse or write traffic.
This experiment does not convert it to array issues saved or
device energy. It distinguishes a common encoder property
from isolated panel metrics and exposes a consequence of the
shared nonlinear receiver.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50064273300)
checks both complete panels. Two earlier attempts exhausted
the bounded memory when retaining unused composed kernels.
The next run found a local filename typo. The streamed
coefficient loader now preserves the older replay results
where the captures overlap. The [archive index](index.json)
retains all sources and logs.
