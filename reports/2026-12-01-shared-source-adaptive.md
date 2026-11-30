# A simple live source-error gate gives little additional compression

## Controlled comparison

The fixed shared-reader experiment motivates testing an input-dependent
INT4/INT8 policy. For every original pixel/G32 group `x`, form its INT4
reconstruction `q4`. Select INT4 when
`2^p sum(abs(x-q4)) <= sum(abs(x))`; otherwise select INT8. Scales use current
group maxima and powers of two. The three global policy values `p=3,4,5`
are not calibrated per-layer settings. Both convolution and shortcut receive
one reconstructed input before nearest2 replication. Five upsampling blocks
and the same four already reused SANA inputs match the fixed-format trial.

## Results

| Policy | INT4 groups | Logical bytes / BF16, including tags | Image PSNR, dB |
|---|---:|---:|---:|
| Fixed INT8 control | 0% | 0.531250 | 47.893524 |
| Source-L1, p=3 | 11.614381% | 0.504167 | 43.092959 |
| Source-L1, p=4 | 0.013138% | 0.533170 | 47.869261 |
| Source-L1, p=5 | 0% | 0.533203 | 47.893524 |

At `p=3`, logical representation bytes fall only 5.098% relative to the
fixed INT8 control, while image fidelity decreases by about 4.80 dB. At
`p=4`, only 1,877 of 14,286,848 groups select INT4; their payload reduction
does not pay for the mode bitmap. At `p=5`, all groups select INT8 and output
arrays match the fixed INT8 trial, while representation bytes increase by
1,785,856 mode-bitmap bytes.

The conditional hardware proposal would encode 457,179,136 INT4 candidate
values in every case, then re-encode respectively 404,080,608, 457,119,072
or 457,179,136 values as INT8. This is approximately 1.884, 2.000 and 2.000
encoding value-visits per source value, before maxima, residual reductions
and comparison. These counts are not cycles, operation-equivalent energy
or a complete circuit estimate. The vectorized software actually computes
both candidates for all groups; that work is explicitly recorded separately.

**Decision:** do not prioritize this simple gate as a standalone optimization.
It supplies a useful low-cost-statistic baseline and a negative result, but
does not yet justify its metadata and encoder work. There is no validated
generation-quality acceptance threshold here. The next comparison should
use producer structure and receiving operations rather than merely tune this
global threshold on the same four inputs. In particular, source precision,
nearest2 repetition, transform-zero preservation and fixed physical K tails
interact; source-L1 distortion alone does not capture those effects.

## Evidence and limits

Clean numerical source `e35d4136a353e568e59dde6ae0a076e7f63e9fd6`, unchanged
engine `9c2c28692c37680d9707e3f3c601418af67579ce`. The immutable archive
`statistics/2026-12-01-shared-source-adaptive` preserves one report and 19
logical attachments: 16 per-input raw/image containers, captured inputs,
their manifest and the log. It uses content deduplication where attachments
are identical. Complete native references reproduce the captured outputs.

An independent audit verifies eight declared source hashes, all numerical
output metrics and BF16 image conversion, complete selected-reader call
coverage, code/scale/mode bytes, group counts and conditional re-encode
counts. Fresh restoration and numerical re-audit reproduce the case CSV
byte for byte. Original source operands are not archived; per-group gate
decisions and source-error diagnostics cannot be independently re-derived
from the final images. Unit tests cover the gate's selected fixed-format
reconstructions, threshold monotonicity, tails, zeros and overflow rejection.

```sh
.venv/bin/python scripts/sana_shared_source_pilot.py \
    --inputs results/decoder-inputs-holdout-20261123 --count 4 --skip-fixed \
    --threshold-shift 3 --threshold-shift 4 --threshold-shift 5 \
    --output results/shared-source-adaptive-reproduction
.venv/bin/python scripts/report_shared_source.py \
    --archive reports/statistics/2026-12-01-shared-source-adaptive \
    --output results/shared-source-adaptive-independent-audit
```

This criterion constrains relative source-L1 error, not output error. Native
weights and convolution arithmetic remain unchanged. No packed source memory,
hardware timing or energy is implemented. INT4 storage implies no new array
throughput. The broad ideas of online precision assignment and quantization
before lowering already have prior art; this trial establishes no novelty.
