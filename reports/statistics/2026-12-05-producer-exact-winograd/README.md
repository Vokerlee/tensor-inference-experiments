# Producer-grid exact Winograd evidence

- [First native campaign](producer-exact-winograd-20261205/report.json.gz):
  four cases on all48 frozen operators.
- [Failed expanded campaign](producer-exact-winograd-v2-20261205/report.json.gz)
  and its [traceback](producer-exact-winograd-v2-20261205/execution.log):
  previous-report variable shadowing; no operator result was saved.
- [Corrected expanded campaign](producer-exact-winograd-v3-20261205/report.json.gz):
  all seven cases and exact replay of every original case/statistic.
- [Independent audit](producer-exact-audit-20261205/report.json.gz):
  212336640 integer values,31653888 FP32 output values and336 quality records.
- [Interpretation and reproduction](../../2026-12-05-producer-exact-winograd.md).

Each campaign directory includes its execution log and terminal job command.
Four compressed reports and104 attachments preserve all96 small NPZ statistic
containers, four logs and four job states. Complete encoded operands and outputs
are regenerated and checked by identity rather than stored again. Local archive
attachments are immutable hard links. Archive verification checks preservation;
the independent audit checks numerical/work assertions. Neither establishes
whole-network quality or target cycles/energy.
