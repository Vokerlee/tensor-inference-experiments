# Adjacent Winograd tile-basis opportunities and negative gates

Two saved native SANA decoder inputs supply 24 convolution operators and
16 captured 6×6 patches per operator/input. Each patch gives four genuinely
adjacent F2 tiles for one 4×4 output region. They are distinct from the older
uniformly sampled Winograd-coordinate capture, whose tile rows are not adjacent.

Four JSON reports and four execution logs preserve the first source-only screen,
the extended source/output-oracle screen and their independent audits. Ninety-six
NPZs retain all per-region tile-row energies, natural K256 activity, eight common
masks and selected masks. The extended report also stores output-row spectra.
All original operator containers and FP64 references are hash-bound regenerable
parents; they are not duplicated here. All spectra and counts are retained,
including zero-benefit cases and unfavorable inverse-work comparisons.

The source-only producer uses clean `9c25e8ce`; extended producer uses `68cf105f`;
independent auditor uses `3340274b`. The auditor imports neither producer nor
screen helpers, reconstructs transforms with explicit matrices and checks all
192/576 cases. Output FP64 spectra use a stated tolerance across different
reduction orders, not a byte-equality claim. Ten tests include explicit biased
convolution against all eight masks, commuting inverses, source geometry and
deliberately corrupted spectra/decisions/counts.

The output-informed oracle uses already completed FP64 references. It is not a
runtime source selector. Uniform channel bias cancels in Haar detail rows; DC
is protected. Its error describes an ideal real-linear omission with unquantized
sources/weights, not a newly executed INT8 receiver, nonlinear decoder trajectory
or generation-quality measurement. The source oracle does not bound output error.

Potential vectors use K256 and one N128 panel in raw operator rows. Whole-output
comparisons must multiply by ceil(output channels/128); input transform work can
be reused across those panels only with a legal charged schedule. Eight Haar
additions per four values refer to the factored butterfly graph; FP64 reference
expressions are not hardware scheduling. Half scaling, natural-zero inverse
simplification, scale/encoder operations, buffers, weights, ports and energy
are outside these component counts. No CUDA time is used as target timing.

After restoring the two existing common-output captures, reproduce the extended
screen/audit from clean source revisions:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/winograd_tile_basis_screen.py --capture results/sana-discovery-common-winograd-observer-20261202/report.json results/sana-followup-common-winograd-observer-20261202/report.json --tolerance-bits 4 6 8 10 12 16 --output results/winograd-tile-rerun
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_winograd_tile_basis_screen.py --candidate results/winograd-tile-rerun/report.json --output results/winograd-tile-rerun-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-winograd-tile-basis
```

Jobs were sequential, CPU2, MemoryMax1800/High1500MiB and zero swap. The first
screen peaked at102360 KiB. No new models, dataset downloads or GPU jobs ran.
