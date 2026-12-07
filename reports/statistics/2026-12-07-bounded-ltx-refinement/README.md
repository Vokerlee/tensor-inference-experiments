# Bounded real LTX projection comparison

[index.json](index.json) preserves five complete reports: the original five-policy
comparison, paired six-policy comparison, first independent audit, instrumented
audit repeat and verification summary. [evidence.json](evidence.json) binds
executed source versions, tests, source-join checks, four rejected source-record
corruptions, failed-attempt logs and resource instrumentation. No checkpoint,
captured source, gate or neural output tensor is copied.

Canonical paired source is clean public
`4017a9f929d68e6ebca53a813ad0882878ec06b1`. All original five cases are reproduced
exactly. Six complete native weight tensors match their historical FP32 hashes
while only bounded BF16 row blocks are read. The27 focused tests pass. Independent
dense oracles verify1,179,648 output words and47,185,920 integer words/product
chains, with source quantizers, selectors and sparse products excluded.

Restore original pinned weights and hashed captures, then use fresh destinations:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_refinement.py \
    --capture results/ltx-portable-native-projections-v2-20261202 \
    --weight-provenance results/ltx-portable-projection-probe-20261202/report.json \
    --source-provenance results/shared-affine-portability-20261207/report.json \
    --weight-capture reports/statistics/2026-12-02-ltx-causal-projection-risk/ltx-native-main-projections-20261202/report.json.gz \
    --affine9 --output results/fresh-bounded-ltx-refinement
```

Run without `--affine9` for the original five controls. Add `--compare
.../report.json` to require exact reproduction of all earlier case records.
Audit the six-policy run with `audit_bounded_ltx_refinement.py --source
.../report.json --output results/fresh-bounded-ltx-audit`.

Numeric runs use200MiB/no swap/one CPU and a live2.5GiB Windows-headroom guard,
with peak reported RSS103,560/110,696KiB. The first audit reports an anomalous
1,117,260KiB without a captured original VmHWM/cgroup peak; its cause is not
established. The instrumented repeat verifies all results again with observed
VmHWM96,260KiB, cgroup memory.max/peak209,715,200 bytes and zero OOM events.
Its log and failed initial profiling wrapper are retained verbatim.

These are twelve predeclared local four-row projections on reused data. Gate
weighting is diagnostic; no complete generation, task quality, hardware time,
physical energy or novelty result is inferred. Native integer modes remain
proposals. Source and weight quantization errors may interact. Uniform affine9
is a strong established baseline, not a new algorithm. Hardlinked evidence
is immutable; reruns need fresh directories.
