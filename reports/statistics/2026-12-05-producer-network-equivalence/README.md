# Producer substitution on actual whole-network trajectories

Two complete reports preserve a one-image smoke and a 100-image substitution
gate against independently audited parent runs. Both use the same existing
cached inputs and checkpoint. The checker substitutes causal producer128 source
cells for whole-tensor source coding in early8-a, early8-w and shape-hybrid4.
All 5,400 receiving records and all logits of the 100 run are byte-identical to
the parent; 4,200 actually early-coded sources also match direct codes, exponents
and widths. Each source is the current modified trajectory's actual input.

This is equivalence to the parent's declared algorithm, not another independent
integer oracle, new accuracy evaluation or hardware-efficiency proof. Direct
coding inside the checker is offline verification work, not proposed runtime
controller work. Parent numerical audits remain separate. Native outputs match
before substitution on all inputs and after restoration on the first input.
Original norms remain the framework-owned current-input calculation; numerical
batching does not implement its streaming hardware or prove bank/port service.

Source revision 886f5426 and script hashes pin the executed checker/adapter.
All source identities, code/scale hashes, current-call equivalence counts, saved
logits/labels and both logs are bound by `index.json` and `evidence.json`.
Raw inputs/checkpoints and parent traces are not duplicated. Parents are in the
[whole-network capsule](../2026-12-05-grn-paired-inference/README.md).

Reproduce from a clean source revision with restored parents and cached inputs:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-producer-network-equivalence
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/check_grn_producer_network.py --parent results/grn-paired-100-20261204/report.json --audit results/grn-paired-100-audit-20261204/report.json --output results/grn-producer-network-rerun
```

Jobs were sequential, offline, two CPU cores, MemoryMax 1800/High 1500 MiB and
zero swap. No new checkpoint or dataset was downloaded. CPU RSS is a resource
guard, not a modeled accelerator measurement. Source-only hardware-cost
alternatives remain in the separate producer-range capsule.
