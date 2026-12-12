# Complete finite causal-controller evidence

Hosted [run 48997297935](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48997297935),
job 150705442859, source `67dc275228dd8fee79aa95caa7d8196f85078557`.
The immutable source is retained as `research/monotone-controller-source-20261212`.
The complete log records Python 3.12.16 and the owning NumPy 2.5.4 pin.

- `evidence.zip`: complete `report.json` and independent `audit.json`.
  Four fixed controller families, sixteen cuts, all 496 binary-search
  queries, 236 paired source probes with actual state words, 24 interval
  score/correction/support records, and all 278 negative-feedback trajectories.
  Literal controller definitions are retained at the immutable source.
- `hosted.log.gz`: complete successful job log, including eleven tests
  and the original restoration capsule.
- `manifest.json`: exact file/capsule/log hashes, source hashes and run handles.

The capsule has 19,491 bytes; the compressed full log has 26,964 bytes.
Extract `evidence.zip` into an empty directory to restore both JSON files.
The immutable workflow regenerates the family and reruns the independent
replay and corruption tests. No hosted artifact, model or cache is required.

The full source alphabet between -1/4 and 3/4 is accessed through ordered
binary32 indices. It is not exhaustively enumerated: the terminal-segment
claim depends on the declared monotonicity of actual finite prefixes.
Every executed search and retained boundary probe is replayed exactly.
The negative-feedback midpoint families are completely enumerated only at
the four prespecified lengths 1, 2, 4 and 8.

Numerical execution occurred only on bounded standard hosted CPU. Local work
retained and hashed bytes without running numerical scripts or tests.
Timing/RSS describes that CPU job, not accelerator time or physical energy.
These are constructed scalar references, not measured network prevalence,
expensive-producer savings or a new general verification theorem.
