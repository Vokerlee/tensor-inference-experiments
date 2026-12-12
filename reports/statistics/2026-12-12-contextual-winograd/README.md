# Complete numerical-continuation witness evidence

Hosted run [48984275599](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48984275599),
job 150664035497, source `74ffa7db9bd0723d84e6a0554319630cd78ee1a3`.
The immutable source is retained as `research/context-state-source-20261212`.
Python 3.12.16 and the owning NumPy 2.5.4 pin are recorded in the complete log.

- `evidence.zip`: the complete `report.json` and independent `audit.json`;
  all 114 cases, source/decoded words, actual codec bytes/header, source-query
  controls, full transformed words, scale/ratio words and integer codes.
- `hosted.log.gz`: complete successful job log, including seven tests and
  the original capsule; its bytes and source identities are in `manifest.json`.
- `initial-failed.log.gz`: complete first job log. Producer and independent
  replay passed, but one corrupted-scale test supplied a non-binary rational
  to the exact-word formatter before its expected rejection. The fixture was
  corrected; the initial run/source/failure are retained in the manifest.
- `manifest.json`: exact capsule/log/file hashes and immutable run handles.

The capsule has 14,894 bytes. No weights, model data or activations were
downloaded. Numerical execution occurred only on the bounded standard hosted
CPU. Timings and RSS in the log describe that job, not target hardware.
No cache or workflow artifact is needed to restore the report.

The source workflow reruns the complete fixed family and independent checks.
It uses the existing NumPy-only `bf16_query_window` base view. Lossless escape
views and half-range continuations have distinct contracts and are not assumed
to have identical source payloads. This evidence establishes constructed
compatibility cases, not neural prevalence, convolution quality or energy gain.
