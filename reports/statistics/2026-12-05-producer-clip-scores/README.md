# Live producer clipping score evidence

- [Complete native campaign](producer-clip-scores-20261205/report.json.gz):
  all48 operators, five controls, every selection/alignment/work/output identity.
- [Independent audit](producer-clip-audit-20261205/report.json.gz):
  176947200 integer values,22609920 FP32 output values,317952 candidate-score
  pairs and240 quality records.
- Both directories include execution logs and terminal commands.
- [Interpretation and reproduction](../../2026-12-05-producer-clip-scores.md).

Two compressed reports and52 attachments retain all48 NPZ containers with
current scores, prepared weight energies, exponent/choice arrays and per-region
errors, plus two logs and job states. Complete new encoded tensors/outputs are
regenerated and checked by identity. Local attachments are immutable hard links.
Preservation and numerical audits do not establish full-network quality or
target hardware energy/timing.
