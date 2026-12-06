# Strong raw-source controls survive the frontend numerical check

Original BF16 source storage must compete with our producer encoding on its
best practical terms. This comparison checks known reduced-intermediate and
rematerialized input transforms before using their storage sizes in a memory
model. It does not introduce a new Winograd algorithm or quantizer.

## Matched numerical intervention

Use the same 48 frozen SANA decoder operator cases, prepared coordinate/K256 W8
weights, original biases and old FP64 convolution references. All source values
remain unchanged. Each frontend executes post-transform dynamic A8 encoding
and actual integer products. Both historical late inversion and the known
K/column scatter inverse are evaluated offline, never used to select a mode.

Pooled local relative L2 norms, with the historical late inverse:

| Frontend | Capture 0 | Capture 1 | First-stage element width |
|---|---:|---:|---:|
| Historical FP32 | 0.018390318 | 0.017366422 | 4 bytes |
| Fixed vertical-first FP32 | 0.018390318 | 0.017366422 | 4 bytes |
| Fixed horizontal-first FP32 | 0.018390317 | 0.017366423 | 4 bytes |
| Vertical-first BF16 intermediate | 0.018398718 | 0.017242439 | 2 bytes |
| Horizontal-first BF16 intermediate | 0.018359372 | 0.017347742 | 2 bytes |
| Both transform stages BF16 | 0.018520442 | 0.017278209 | 2 bytes |
| Direct coordinate rematerialization | 0.018390317 | 0.017366423 | no retained first stage |
| Historical FP32, reciprocal encoder | 0.018390272 | 0.017366401 | 4 bytes |

Every case issues 110912 INT8 vectors per capture under the existing zero-work
rules. Intermediate precision does not reduce this count. Direct coordinate
rematerialization uses 48 rather than 32 scalar transform additions per window
and channel; fewer retained values are not automatically less work.

Vertical-first BF16 changes each operator's error norm by factors from
0.98537 to 1.01965 relative to historical FP32. Horizontal-first BF16 factors
range from 0.99040 to 1.01140; rounding both stages reaches 1.02834 in the worst
sampled case. Favorable pooled errors can include cancellation and do not prove
that rounding improves task quality. A full modified trajectory remains needed.

## Arithmetic details that must not be hidden

Reciprocal/multiply encoding uses the same containing step as division. It changes
902 codes across both captures. Exact rational ratios favor division for 558
changed codes and reciprocal/multiply for 344. Neither implementation is a
universally exact replacement for the other. Output differences and error cross
terms are preserved; step preparation and reciprocal hardware remain unpriced.

The scatter inverse changes FP32 association. Its pooled output-delta squared
norm is about 1.34e-5 relative to the historical output for each capture; this is
small but is not word identity. Dense and sparse input transforms can also differ
in signed-zero words despite equal numerical values. Both cases are audited.

## Consequence for the memory comparison

Include raw BF16 with FP32 and BF16 staging, direct rematerialization, and a
window-local transform followed by a local four-coordinate INT8 cache. The last
control can avoid keeping an FP32 first-stage plane for every spatial window.
Its bounded aliasing, scale barrier and bank schedule still need implementation;
the present reference materializes arrays and does not establish that schedule.

Charge source retention/rereads, current range statistics, scale and code writes,
weight contexts and result lifetime jointly. Allow smaller raw-source cohorts
and materialized transformed INT8 in general memory. Neither logical widths nor
host timings establish a throughput or energy advantage for our codec.

## Verification and reproduction

The [complete evidence](statistics/2026-12-06-raw-winograd-frontends/README.md)
contains all per-operator and per-region statistics, successful bounded runs and
both failed audit attempts. The successful NumPy audit checks 283115520 integer
group values and 72351744 output values with matching fingerprints and statistics.
It imports no producer transform, encoder, digit-product or collector implementation;
the hash-bound reader and final metric helper remain shared. Ten affected tests
cover both axis orders, BF16 rounding, signed zero, K tails and halfway encoding.

At clean public native source 9e26c0da, with the pinned old inputs available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_raw_winograd_frontends.py --parent results/winograd-post-precision-v2-20261205/report.json --output results/raw-winograd-frontends-20261206
```

At clean public audit source bd0fcc72:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_raw_winograd_frontends.py --source results/raw-winograd-frontends-20261206/report.json --output results/raw-frontend-audit-v3-20261206
```

Use fresh destinations and recorded resource limits. All controls reuse old
captures; historical baseline replay is not a new independent measurement.
