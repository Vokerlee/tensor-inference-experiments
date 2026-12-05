# Matched Winograd packet storage

- [Complete packet probe](winograd-packet-storage-20261205/report.json.gz):
  every bank/source identity, candidate format length, selected stream hash,
  directory/padding/read inventory, shared scale allocation and zero context.
- [Independent original-code replay](winograd-packet-storage-audit-20261205/report.json.gz):
  655360000 bank values and 71565312 source values, all complete stream hashes
  and saved representative packets.
- [Matched pooled/per-operator summary](winograd-packet-storage-summary-20261205/report.json.gz):
  zero-aware live-dense controls, two layouts and conditional write interfaces.
- [Probe log](winograd-packet-storage-20261205/execution.log),
  [audit log](winograd-packet-storage-audit-20261205/execution.log) and
  [terminal bounded-job record](winograd-packet-storage-20261205/queue-state.json).
- [Interpretation and reproduction](../../2026-12-05-winograd-packet-storage.md).

All 48 small NPZ containers retain one actual packet per selected format/tag
within each operator/corpus. Complete encoded weight and operand streams are
regenerated from the hash-bound original inputs instead of being duplicated
here. The independent audit rebuilds their complete byte streams and compares
both tight/aligned SHA256 identities, not only the retained witnesses. Scale
arrays are similarly regenerated and checked against their shape/dtype/hash.

`index.json` retains three compressed canonical reports. `evidence.json` maps
51 logical attachments to retained files. Completed attachments use local hard
links; do not modify their original result files. Hash preservation is distinct
from the numerical/codec audit. Parent captures, checkpoints and quantization
quality evidence remain in the existing capsules and are not copied again.
