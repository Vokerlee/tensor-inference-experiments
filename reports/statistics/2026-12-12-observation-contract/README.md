# Complete observation-specific reference evidence

Hosted [run 48999972947](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48999972947),
job 150714103123, source `cb6e64837a1dc5bbefea49a93f819a09ac4dba6e`.
Immutable tag: `research/observation-contract-source-20261212`.
Python 3.12.16 and the owning NumPy 2.5.4 pin are recorded in the complete log.

- `evidence.zip`: complete producer report, independent audit and 24 panel
  containers. All 27,268 row/panel endpoints, both enclosure certificates,
  original strict acceptance reductions, new numeric element-box reductions,
  candidate/reference BF16 absolute maxima and source hashes are retained.
- `hosted.log.gz`: complete successful job log, including eleven tests and
  the original restoration capsule.
- `manifest.json`: exact capsule/file/log hashes, immutable source and run handles.

Extract the 439,680-byte ZIP into an empty directory to restore all 26 files.
The original inputs are the existing 24 audited operator containers under
[`2026-11-24-selective-reference`](../2026-11-24-selective-reference/README.md).
They are referenced by their original paths and SHA256, without duplicating
neural operands, models or weights. The immutable workflow sparsely checks out
those input containers and reruns the full producer, independent integer audit
and controls. No hosted artifact, model download or cache is required.

The integer auditor checks all 3,441,104 candidate/reference/bound entries,
bitwise repaired BF16 outputs and every panel claim. NumPy only decodes its
containers; the arithmetic oracle imports no producer implementation.
The paired backends evaluate the same twelve operators, not 24 independent
networks. Finite arithmetic assumptions of the old candidate bounds remain
in force, including the conditional Tensor Core model.

Execution occurred only on bounded standard hosted CPU. Local work read,
retained and hashed bytes without running numerical scripts or tests.
The producer used 55,932 KiB peak RSS and 0.95s; independent audit used
48,736 KiB and 4.44s. These are replay resources, not modeled hardware
latency, producer-observer cost or accelerator energy.
