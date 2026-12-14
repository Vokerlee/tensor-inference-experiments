# Conditional FP8 action observations and policy witnesses

Frozen source: `8164784e548f670d13b632b0905054aea7957f84`, tag
`research/action-observations-source-20261214`.
[First hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49187227507),
job `151313660637`, completed successfully on its first execution.

This reference uses finite BF16 numerical inputs, a fixed positive absolute
encoding-error tolerance and covered nearest reconstruction in E4M3FN/E5M2 at
integer power-of-two scales. It models conditional observation and a selected
format/scale witness. It does not execute native casts, GEMM or a neural model.

## Retained evidence

`evidence.zip` preserves all six members: `native.json`, `streams.json`,
`joins.json`, `oracle.json`, `report.json` and `audit.json`. The complete hosted
log is in `hosted.log.gz`. `manifest.json` binds every member, the new and
unchanged source files, the prior seed, source revision and hosted resources.
The ZIP is95,263 bytes; its raw members total1,999,079 bytes.

- 130,560 new canonical singleton states reuse the **already verified**
  first-failure/precision fields of every finite BF16 word at two tolerances.
  The prior seed is the unchanged [floating-observation capsule](../2026-12-14-floating-observations).
  This is an explicit dependency, not a second fresh numerical audit of those fields.
- 52 ordered fixtures,3348 prefix states and14,640 short-source joins are
  checked against the independent raw FP8 bitfield/nearest-codebook oracle.
  All1304 distinct oracle source/tolerance answers over the declared scale
  range are retained as bit vectors with complete source values.
- Both format-priority orders and allowed-scale gaps are checked. Eight
  tail-only queries expose the incompleteness of naive core intersection;
  retaining outer representatives supplies legal witnesses.
- Exact-scaling and deletion counterexamples are reconstructed independently.
  Five deliberately corrupted records are rejected. Eight boundary contracts pass.

The conditional reference enables1737 precision checks versus15,442 for the
complete two-check control with the same prefix-refusal stop, over these
specified fixtures and chunk sizes. This inventory does not price range/grid
extraction, enable logic, reductions, ports, encoding or source storage. The
fixtures are not a neural workload distribution, and this is not an energy,
throughput or optimal-acquisition result. Direct tentative encoding/replay and
equally fused acquisition remain separate strong implementation controls.

## Reproduction

Use the frozen tag and Python3.12.16; these checks require only the standard
library and retained seed. The hosted workflow additionally bounds resources.

```sh
python -m unittest discover -s tests -p test_action_observations.py -v
python scripts/probe_action_observations.py --output results/action-observations
python scripts/audit_action_observations.py results/action-observations
```

The finite checks do not establish all tolerances, infinite scales, a minimum
state size, native arithmetic, task quality, hardware timing or energy.
