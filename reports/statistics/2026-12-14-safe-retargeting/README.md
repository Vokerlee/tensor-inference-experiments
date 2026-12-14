# Original-source error preservation under native-code retargeting

Frozen source: `df9c645bc2112252c4a8d7c6274bcf400404a749`;
tag `research/safe-retargeting-source-20261214`.
[Hosted first-success verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49196964261),
job `151345143602`. Pinned Python 3.12.16, standard Ubuntu CPU, no extra packages,
models, cache or uploaded artifacts. No local numerical execution.

## Result and numerical contract

The reference encoder retains one finite FP8 byte per value plus the original
source observation, format/frame and source/version bindings. It chooses the
minimum admitted significant precision and its coarsest safe grid. Retargeting
receives only this immutable state. Exact code conversion and target-range
clipping preserve the original fixed absolute source-error allowance for the
admitted covered E4M3FN/E5M2 actions in this finite suite.

- Eight interface/state contracts passed.
- 526 complete records: 270 signed exact-code witnesses, 237 separated-error
  witnesses, 15 core cases and four group joins.
- 2781 admitted transformations independently checked against original sources.
- 269 distinct numerical fresh-RNE signatures, with zero signs identified;
  the 237 separated values support the stated independent-scalar lower-bound
  witness. The general mathematical lower/upper arguments are not machine proofs.
- 366 emitted values differ from fresh source-based RNE while satisfying the
  same original error allowance. Exact RNE is deliberately a different contract.
- Five prescribed corruptions rejected by the independent auditor: source,
  epsilon, frame, stored payload and target payload. Runtime authentication of
  arbitrary damaged data is not supplied by that audit.

The suite includes format-selection and missing-scale negative controls,
range clipping, zero/refusal, subnormal and extreme-exponent encoding, and
shared-action merges. Source maxima, first grid failure and required precision
are checked independently. The independent auditor imports the older raw
bitfield/codebook oracle, never the new candidate or producer.

## Complete reproducibility evidence

[evidence.zip](evidence.zip) contains every source BF16 word, header, stored byte,
frame, binding, queried output/error, independent answer and negative control in
`cases.jsonl`, `controls.json`, `report.json`, `oracle.jsonl` and `audit.json`.
No sampling of the retained finite records was performed.

Compressed capsule: 55,271 bytes; raw members: 2,968,306 bytes.
SHA-256: `1e97a0ef9713f5ccfa080cd3d2a0ba2d3dbc8795d11948b48016f22d95e99b34`.
[manifest.json](manifest.json) binds all eight source files and the frozen
protocol hash. [hosted.log.gz](hosted.log.gz) preserves the complete 132,448-byte
raw hosted log. Earlier sources and evidence capsules were not regenerated.

The source workflow, [candidate](../../../scripts/safe_retargeting.py),
[producer](../../../scripts/probe_safe_retargeting.py),
[independent auditor](../../../scripts/audit_safe_retargeting.py) and
[tests](../../../tests/test_safe_retargeting.py) provide the commands and cases.
The producer creates a fresh output directory and refuses to overwrite results.

## Limits and resource accounting

This is exact rational/bitfield reference validation, not native casting, GEMM,
neural task quality, hardware timing, energy, minimum whole-block state or an
optimal controller. Source observation, initial retention/coding, metadata,
frames, immutable staging, temporary outputs, conversion ports and recovery
remain paid. No exact original-BF16 fallback or tighter later tolerance is
provided. Scale-menu holes require refusal or a separate inclusion proof.

The full signed-E4 506-class future-code construction is outside this executed
scope. Integer-format extensions, all-source/all-tolerance proofs and arbitrary
views/transforms are also outside it. One-byte payload width is not a two-byte
packed-header or complete resident-memory implementation.

Verification wall times were 0.13 / 4.32 / 4.04 seconds for contracts, producer
and independent audit; maximum RSS was 17,652 / 21,892 / 51,004 KiB. These are
hosted verification resources, not accelerator performance measurements.
