# Exact controller-potential evidence

Canonical source: `cfa7bacf1d7fc683265070b3ff0d2e61ab518a3d`, immutable tag
`research/controller-potential-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49060626950)
and job `150911105561` completed successfully with eight tests.

`evidence.zip` preserves all seven files: the complete scalar rounding kernel,
all 65,536 initial potentials, joint-drift digest and complete slack histogram,
exact probability traces, deterministic and hysteresis controls, producer report
and independent audit. `hosted.log.gz` retains the full job log. `manifest.json`
binds both archives, every member and all seven executed source files by SHA-256.
The ZIP is 199,353 bytes. No local numerical replay was performed.

The joint table is losslessly specified by the frozen four-loop enumeration over
states and inputs 0..15, with a SHA-256 of every serialized row and the complete
slack histogram. All 65,536 rows were recomputed by the independent hosted audit;
the digest is not a claim that arbitrary omitted tuples were tested.

The potential table uses exact rational values. Fourteen initial gaps retain every
probability law at steps 0..64, rather than sampled random paths. The auditor
imports neither the producer nor its rounding/potential helper, uses an independent
first-step recurrence, and rejects four deliberately corrupted evidence variants.

These are finite arithmetic checks, not a proof of the general formulas or a
measurement of neural accuracy, hardware energy, throughput or simulator speed.
See the [interpretation](../../2026-12-13-controller-potential.md) for premises and
the fixed BF16/FP8 logical-clock application.
