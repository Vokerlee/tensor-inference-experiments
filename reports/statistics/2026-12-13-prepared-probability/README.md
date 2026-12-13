# Prepared probability source and native receiver evidence

Frozen source `0be01f9ecd12cdbe6300582a2b34673fa39edcc5`, tag
`research/prepared-probability-source-20261213`;
[successful first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49123042532),
job151108462432. Python3.12.16 on the standard hosted Ubuntu24.04 CPU.
No additional packages, models, cache or artifacts; no local numerical execution.

`manifest.json` binds all nine source files, ten capsule members, complete log,
immutable source revision and resource readings. `evidence.zip` is a lossless
2,679,185-byte archive; `hosted.log.gz` retains the complete hosted log. Capsule
members contain every BF16 source word, native QK/PV reduction heap, exponential
input/output, both denominator heaps, FP32/BF16 outputs, prepared events and
queries, cache dirty masks, scalar bounds, rejections and independent audit.
Packed word arrays are little-endian uint32, or uint16 for original BF16 inputs,
encoded in base64. Tree layout is leaves followed by successive balanced
levels, root last. Cache updates bind to the corresponding full target heaps;
they do not discard updated numerical words.

The eight tests, producer and independent auditor completed within their
45/90/180 CPU-second and 60/120/210 wall-second limits, respectively, each with
a 256MiB virtual-memory limit. Their CPU user times were0.07/1.86/14.06seconds;
maximum RSS21,304/96,848/101,172KiB. These are verification resources, not
inference performance, simulator speed or device energy.

To reproduce in an isolated environment, check out the immutable tag and run
the unit suite, `scripts/probe_prepared_probability.py --output
results/prepared-probability`, then `scripts/audit_prepared_probability.py
results/prepared-probability`. The pinned workflow specifies the exact commands
and resource limits. The auditor imports neither candidate nor producer; it
reuses only the earlier exact rational IEEE primitives and independently checks
every source binding, exp rounding bracket, response and cache update.
