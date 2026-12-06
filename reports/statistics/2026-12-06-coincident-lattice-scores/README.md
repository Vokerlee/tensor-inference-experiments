# Scalar and packet score-activity evidence

Two complete336-entry source replays retain every source identity, score,
uncertainty margin, mode identity and divergence histogram. The second adds
a zero-only packet control; all old source/score/mode identities match.
Both original containers and direct-parent FP4 identities are verified.
Reports preserve29687808 valid values and both selectors without changing
any receiving multiplication or model trajectory.

Use publicba2d8253cd2f0a4ea24c1def4408b1e8b172b013, the existing pinned
requirements-modern-models.txt environment, engine submodule and
[parent source capsule](../2026-12-06-microscale-generative-source/README.md).

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_coincident_lattice_scores.py --parent results/microscale-generative-source-20261206/report.json --output results/coincident-lattice-reproduction
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-coincident-lattice-scores
```

Thirty-five focused gate/selector/frontend tests pass. Every actual integer
score and both mode arrays match the dense oracle. This is not an independent
complete hidden-activation replay or hardware switching measurement. No source
arrays/checkpoints are copied; small attachments are locally hardlinked.
CPU duration is a host diagnostic. Candidate queries, equality tests and the
reduction structure remain costs. Scalar inactivity is not packet inactivity,
free compaction, reduced array issue or an energy percentage.
