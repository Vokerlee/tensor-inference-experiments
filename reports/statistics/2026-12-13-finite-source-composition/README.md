# Complete finite-source composition evidence

Canonical source: `5e8f0b5370a00e06e6fff939697268ce3dbb5d53`.
Tag: `research/finite-source-composition-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49079612339),
job150971404812: success on the first frozen run, Python3.12.16/standard library.

- `evidence.zip`: all seven JSON members: source formats/admitted values,
  query flags, paired real witnesses, all plans, full independent oracle,
  producer report and independent audit.
- `hosted.log.gz`: complete job log, tests, resource use and encoded capsule.
- `manifest.json`: exact source, log, archive and member hashes; coverage.

Eight tests and the independent rational audit passed. Coverage:33 source-format
models,99 complete admitted states,693 exact numerical actions,132 tolerance
cases and2,772 evaluated finite query flags. Source/error records are shared
across tolerance queries with explicit bindings; no evaluated query was omitted.
All132 paired real witnesses and9,504 plan rows are retained. The capacity2
planner has12 legal plan identities, including underfill and exact fallback.

Independent oracle evidence contains231 continuous subset analyses,297 actual
scale rectangles and990 strict-anchor branches. The source-format checker
enumerated every admitted normalized significand in each declared interval,
including binade boundaries, and checked real-witness nonmembership in the
counterexample region. The physical BF16 example is bound to its actual words.

Four corruptions were rejected: missing admitted middle value, false source-format
membership, changed action error and swapped finite/continuous resource extrema.
The auditor imported neither producer, quantizer helper nor an earlier oracle.

The capsule is35,604 bytes, SHA256
`d83264399ac833c03adf8165c57c5d40a683400916145a286cca849d7ecfddc7`.
Uncompressed members total1,115,837 bytes, within the unchanged8MiB limit.
All six executed sources are bound to the canonical revision.

Maximum hosted resident memory:21,916KiB tests,30,492KiB producer,30,264KiB auditor.
User/system CPU seconds:0.08/0.01,0.18/0.01 and0.25/0.01; wall times0.92s,0.20s
and0.26s. These are verification resources, not modeled accelerator timing.
No numerical replay, packages, models or builds ran locally. This is complete
enumeration of the prescribed source intervals, not all floating-point values.
General proofs, novelty, hardware energy and neural quality remain separate.
