# Compiled predicate and finite observer evidence

Frozen source `74ad70d2fd39397b0c735fe9f3b75a5f13c00611`, tag
`research/compiled-observer-source-20261213`;
[successful first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49126082695),
job151118041337. Python3.12.16 on the standard hosted Ubuntu24.04 CPU; no extra
packages, models, cache or artifacts, and no local numerical execution.

`manifest.json` binds eleven files, including the unchanged earlier native
archive, every new capsule member and the complete hosted log. `evidence.zip`
is a lossless67,648-byte nine-member archive. It retains all compiled regions,
receiver coefficients/cell ownership, source coefficients and rounded constants,
observer operations/words, successful and refused cases, epoch controls,
duplicate bypass and exact-cache fallback charges. `hosted.log.gz` retains the
complete log. The earlier native operands/heaps are referenced by their complete
archive checksum rather than duplicated or recomputed.

Eight tests, producer and independent auditor completed within45/90/180 CPU
seconds and60/120/210 wall seconds, respectively, each with a256MiB virtual-memory
limit. CPU user times were0.06/1.36/14.25seconds; maximum RSS21,368/41,916/43,572KiB.
These are verification resources, not inference/simulator/device performance.

To reproduce in an isolated environment, check out the immutable tag and run
the unit suite, `scripts/probe_compiled_observer.py --output
results/compiled-observer`, then `scripts/audit_compiled_observer.py
results/compiled-observer`. The pinned workflow specifies the commands and limits.
The audit imports neither new compiler nor producer. It reuses explicitly bound
earlier rational IEEE primitives and previously audited native evidence; it does
not newly replay all old QK/PV products or exponentials.
