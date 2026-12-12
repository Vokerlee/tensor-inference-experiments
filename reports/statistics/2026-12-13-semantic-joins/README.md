# Complete semantic-join evidence

Canonical source `f0852e9e1246e55cd9fd84f768904831429e4b42`, immutable tag
`research/semantic-joins-source-controls-20261213`.
The [hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49038663010)
and job 150839513098 passed 16 tests, the complete producer and independent audit.
Python 3.12.16 and the owning NumPy 2.5.4 pin are recorded in the full log.

- `evidence.zip`: all 83 files, including base values/summaries,16 reference-and-
  candidate truth containers,64 complete gate containers, report and exact audit.
  Every one of 16,384 outputs and all 1,024 gate-panels remain present.
- `hosted.log.gz`: complete canonical job log and embedded restoration capsule,
  all 16 tests, source hashes and bounded execution resources.
- `first-source-hosted.log.gz`: complete successful initial 14-test job,
  [run49038234944](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49038234944),
  job 150838110672, source `6d50945a348332fc43c4857702fd70e42d154a64`, tag
  `research/semantic-joins-source-20261213`. Its full 83-file capsule is embedded.
- `manifest.json`: exact file/capsule/log/source hashes and both run receipts.

The second source adds only two required controls: FP32 EMA coalescence with
persistent mode history, and corruption of the original source archive.
No numerical algorithm, sample position, bound, threshold or encoding changed.
All 81 numeric NPZ containers and the independent audit are byte-identical across
the two successful runs. The first log permits restoring its differing source
provenance report without duplicating a second standalone numeric capsule.

Extract the canonical ZIP into an empty directory to recover every result.
The pinned workflow sparsely checks out source and the already-existing
`reports/statistics/2026-12-01-shared-source-adaptive/decoder-inputs-holdout-20261123/inputs.npz`.
The input archive's raw/image members are never decoded. Only the pinned
1,179,648-byte weight slice is range-fetched; full-file identity is checked
against LFS metadata, not by hashing a downloaded full checkpoint. The actual
slice hash is retained. Temporary weight values stay on the hosted runner.

No local numerical imports, tests, builds, renders or model/weight downloads
were performed. Local preservation checked bytes, JSON and NPY headers only.
No paid runner, cache, hosted artifact, model forward or new checkpoint is used.
All claims and the fixed sample's limitations are in the
[report](../../2026-12-13-semantic-joins.md). Run resources describe verification
costs on a hosted CPU, not hardware simulation speed or energy.
