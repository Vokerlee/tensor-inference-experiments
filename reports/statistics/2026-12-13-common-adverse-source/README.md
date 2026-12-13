# Complete common-adverse-source verification evidence

Canonical source: `11403fc3316fb5ce46450763d7f3920d7d862d4e`.
Tag: `research/common-adverse-source-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49077905530),
job150966055822: success on the first frozen run, Python3.12.16/standard library.

- `evidence.zip`: all seven JSON members, including source representatives,
  every action, every plan, four negative controls, complete independent oracle
  branches and audit metadata.
- `hosted.log.gz`: complete job log, tests, resource use and encoded capsule.
- `manifest.json`: exact source, log, archive and member hashes; coverage.

Eight tests and the independent rational audit passed. Retained coverage:
16 boxes/tolerances,48 coordinate representatives,336 positive action queries,
32 fixed-price cases and2,912 complete plans. Independent oracle evidence has
378 records,816 scale rectangles and2,532 strict-anchor branches. It includes
the28 negative arrangement/action combinations and14 correlated point actions.
Scalar first-failure checks are retained separately.

All14 open/singleton cells in the even-q and signed-INT8 arrangements are present.
The auditor independently enumerated covering, rounding and tolerance boundaries,
checked that none was missing, and checked every cell's numerical codes and plans.
Both correlated states and both varying-price states are complete.

Four corruptions were rejected: outside-interval representative, wrong first-failure
exponent, false universal flag and changed even-control count. The auditor imported
neither producer/construction helper nor an earlier quantizer or oracle.

The capsule is47,313 bytes, SHA256
`126e24cbad1ca2306f2cbf3cf41527aab9129e06f2766bbe72b1f353f742a94a`.
Uncompressed members total964,346 bytes; the8MiB limit is unchanged. The manifest
binds all six executed sources to the canonical revision.

Maximum hosted resident memory:17,464KiB tests,22,880KiB producer,29,468KiB auditor.
User/system CPU seconds:0.09/0.02,0.11/0.03 and0.58/0.01; wall times0.51s,0.22s
and0.60s. These are verification resources, not modeled accelerator timing.
No numerical replay, packages, models or builds ran locally. General proofs,
novelty, finite-source extrema, hardware energy and neural quality are not
established by these finite checks.
