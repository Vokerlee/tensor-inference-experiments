# Complete finite-source observer-floor evidence

Hosted [run 48992329143](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48992329143),
job 150689508737, source `8b9356fac897ad1966e453ba8d39b10f6a880b9e`.
The immutable source is retained as `research/source-observer-floor-source-20261212`.
Python 3.12.16 and the owning NumPy 2.5.4 pin are recorded in the complete log.

- `evidence.zip`: complete `report.json` and independent `audit.json`. All
  seven matrices, fourteen outcomes, forty-four codec controls, static
  descriptors, permutations, proposal/scaled binary64 words, actual source
  BF16 words, integer codes and exact rational receiving errors are retained.
  Matrices are reconstructed by their fixed literal definitions in the source.
- `hosted.log.gz`: complete successful job log, including nine tests and
  the original capsule. No previous failed attempt was replaced.
- `manifest.json`: exact file/capsule/log hashes, source hashes and run handles.

The capsule has 4,149 bytes; the compressed full log has 11,597 bytes. Restore
the two JSON files by extracting `evidence.zip` into an empty directory. The
immutable source workflow regenerates the family and reruns the independent
replay and corruption tests. No hosted artifact, model or cache is required.

Numerical execution occurred only on bounded standard hosted CPU. Local work
retained and hashed bytes without running the numerical scripts or tests.
Timing/RSS in the log describe that CPU job, not accelerator time or energy.
The reference receiving product is ideal real arithmetic. A passed finite
test does not prove a universal theorem, neural relevance or physical savings.
