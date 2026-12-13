# Complete typed safety-composition evidence

Canonical source: `02aca4853d1ae050c7bd4f5bf7eae9107a6e69bb`.
Tag: `research/quantizer-safety-composition-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49081724267),
job150978028114: success on the first frozen run, Python3.12.16/standard library.

- `evidence.zip`: all seven JSON members: atoms, pairs, triples, controls,
  independent scalar/product oracle, producer report and independent audit.
- `hosted.log.gz`: complete job log, tests, resource use and encoded capsule.
- `manifest.json`: exact source, log, archive and member hashes; coverage.

Eight tests and the independent rational audit passed. Retained coverage:
72 atom/query cases with184 states;648 pair cases with4,232 Cartesian states;
72 triple cases with712 Cartesian states and864 permutation/parenthesization
results. All canonical numeric states are retained with source-index bindings.
Six block permutations share their invariant maximum-error comparison rather
than duplicating the same source data. Both merge parenthesizations were evaluated.

The independent auditor imported neither candidate, producer, reference helper
nor earlier oracle. It derived literal scale/code/error records and retained
18 scalar first-failure histories with62 grid-distance evaluations. Controls
include72 zero/empty identities,40 known-point baselines, three query-type
rejections and the component-necessity/locked-alias comparisons.

All four corruptions were rejected: changed cover level, missing Cartesian
source state, replaced alias relation and changed distinguishing-context result.

The capsule is41,595 bytes, SHA256
`9e8e3247ac99861a87f979e06bddc3c2f1b4f907895baeb3ce3924f61df7ee2d`.
Uncompressed members total1,265,570 bytes, within the unchanged8MiB limit.
All seven executed sources are bound to the canonical revision.

Maximum hosted resident memory:17,412KiB tests,29,988KiB producer,29,992KiB auditor.
User/system CPU seconds:0.07/0.01,0.32/0.01 and0.23/0.01; wall times0.96s,0.51s
and0.24s. These are verification resources, not modeled accelerator timing.
No numerical replay, packages, models or builds ran locally. Finite checks do
not execute the general proof or establish novelty, free atom preparation,
hardware energy or neural quality.
