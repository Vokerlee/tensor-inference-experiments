# Typed nonmatrix stage demand and bounded journal replay

[index.json](index.json) preserves three reports: the typed stage profile,
saved-layer journal replay and compact summary. [evidence.json](evidence.json)
binds13 source/log/analysis attachments. No tensors, checkpoints or neural
outputs are copied.

Executed analysis source: `6f7b261ce7b798821959c28d0f548d21f502004f`.
The profile reads three existing completed campaigns,18 non-original cases and
216 layer records. Geometry/row/inverse counts agree, and all recorded script
hashes match their historical Git blobs. This verifies provenance and derived
accounting, not an independent neural forward.

The journal replay actually appends and recovers96 saved nested layer records
across eight modes, with2527783 logical journal bytes and55040KiB peak RSS.
Its changed checkpoint stubs test retirement; they are not scientific complete
case checkpoints. Nine journal tests cover interruption and malformed records.
A separate serialization estimate reconstructs496244657 old full-report bytes
and about85.2MB with case-boundary checkpoints plus a journal. This does not
measure physical filesystem writes, VHD allocation or reclaim current space.

All processing used150–200M/no swap/one CPU scopes. The full256px neural
comparison remains interrupted; no new model execution was performed.
See the [interpretation](../../2026-12-07-post-control-stage-demand.md).

From the experiment repository with the original saved reports restored:

```sh
.venv/bin/python scripts/profile_post_control_stages.py \
    --source results/cpu-sana-normalized-128-20261207/report.json \
    --source results/cpu-sana-ordinary12-256-20261207/report.json \
    --source results/cpu-sana-ordinary12-256-condition1-20261207/report.json \
    --output results/fresh-post-control-stage-demand
```

The attached replay/serialization scripts accept explicit `--repository`,
`--source` and fresh `--output` paths; run them against this repository.
