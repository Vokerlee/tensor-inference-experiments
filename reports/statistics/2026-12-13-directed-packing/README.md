# Complete directed native source and packing-control evidence

Frozen source `6ee65d3eb457ba3bc0650ddaa91e086671da3e0b`, immutable tag
`research/directed-packing-source-20261213`;
[successful first run49114616819](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49114616819),
job151081962652. No failed attempt or protocol retuning.

- `evidence.zip`: all nine JSON members, including every matrix operand word,
  native reduction product/partial and checked output binding, 24 unguarded
  cases, 120 complete serialized guarded records, source walk/plans, compiled
  coefficients, 360 full occurrence profiles, report and independent audit.
- `hosted.log.gz`: complete hosted log, including all test/resource output,
  eleven source hashes and the lossless capsule envelope.
- `manifest.json`: exact file/member/log sizes and SHA256, immutable source,
  tag/run/job, resource metadata and roles of all eleven source files.

The full ZIP is14,245 bytes, SHA256
`43d53251cc4f0ed605562c353dcea1635c12aa30bf4fc04f761bec550c1b6a35`.
The raw hosted log is55,781 bytes. The capsule is complete, not sampled.
Matrix input/output repetition is preserved as checked trace bindings: twelve
unique reductions cover16,384 output bindings, with every operand word checked.
A trace is reused only when both operand word vectors and reduction order match.
This does not assert that a real dense GEMM executes only twelve dots.

`packing_comparison.py` and `finite_window_feeder.py` supply unchanged source
identities only. Their older record/service and policy models are not used.
`audit_packing_comparison.py` supplies immutable exact-rational IEEE primitives;
the new audit independently forms matrix traces, affine records and scalar walk.
The original NumPy providers `common_k_precision.py` and
`producer_affine_quant.py` are bound as text only and never imported. The second
provider's free offsets are a distinct stronger comparator, not executed here.

Eight tests, independent rational replay, all320 four-variable cube profiles,
all40 matrix-source profiles, and six corruption rejections passed. Cube phases
fix the other twelve source cells tozero; cancellation of their comparison
coefficients is checked separately. Individual absolute-cost extrema on all
2^16 sources were not enumerated. General graph complexity, backend conformance,
NN prevalence/quality, target cycles/energy and simulator speedup are unclaimed.
No models, additional packages, caches, artifacts or local numerical execution.
