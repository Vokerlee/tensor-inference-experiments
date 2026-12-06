# Raw BF16 frontend precision, storage and encoding controls

[Native report](raw-winograd-frontends-20261206/report.json.gz) preserves all
48 frozen SANA decoder operator cases: 24 layers, two existing captures,
eight frontends and two output-transform orders. Original patches and weights
are hash-bound; unchanged historical post-A8/W8 outputs are reproduced exactly.
All 48 compact per-region NPZ statistics are retained without full output copies.

[Independent audit](raw-frontend-audit-v3-20261206/report.json.gz) reconstructs
transforms, BF16 rounding, quantization, integer dots and inverse arithmetic
with NumPy. It checks 283115520 integer group values and 72351744 FP32 output
values, their fingerprints, code/scale hashes and every archived statistic.
Input reading and the final metric helper are explicitly shared. Native source
9e26c0da and successful audit source bd0fcc72 were clean and public.

The first audit stopped on signed-zero semantics; the second matched outputs
but found reduction-layout differences in transform statistics. Their incomplete
reports, logs and process states remain alongside the successful third audit.
All eight process files are immutable hardlinks. The archive deduplicates content;
its integrity check is separate from the independent numerical audit.

These are local operator comparisons on old captures, not complete neural
trajectories, new models, implemented bank schedules or target energy results.
