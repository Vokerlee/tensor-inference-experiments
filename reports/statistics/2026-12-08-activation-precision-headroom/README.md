# Activation precision headroom screen

[Complete statistics](results/activation-precision-headroom-private-20261208/report.json.gz),
[hash index](index.json), [source/resource checks](evidence.json) and
[verbatim exploratory prototype](prototype.py) preserve all 48 operator cases.

Dependencies were clean at `eba40130`. The prototype itself was an untracked
source-only override, recorded by hash before execution. It is not a production
encoder, online controller or valid old three-form header implementation.

Replay from the experiments root with `scripts` on `PYTHONPATH`, using the
recorded locally cached work report and standard resource caps. The output
directory is immutable. No new checkpoint or output tensors are needed.

[Interpretation](../../2026-12-08-activation-precision-headroom.md).
