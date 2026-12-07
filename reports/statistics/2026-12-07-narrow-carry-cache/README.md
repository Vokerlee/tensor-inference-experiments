# Narrow exact-correction cache screen

[index.json](index.json) preserves every group/configuration counter and source
fingerprint from the 336-entry screen. No activation/weight/output tensor is
copied. [Resources](resources.json) and logs retain actual numerical/test runs.
Executed clean source: `09a69e96`; source history is retained on `origin/dev`.
The 129-test combined suite includes the unchanged previous cache regressions.

Restore the hashed parent data from
[header-endpoint evidence](../2026-12-07-header-endpoint-receiver/README.md).
Then use a fresh output directory with the pinned environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_narrow_carry_cache.py \
    --source results/header-endpoint-cohorts-20261207/report.json \
    --output results/fresh-narrow-carry-cache
```

All original quantization choices and tensor identities are verified before
screening. Every context/configuration ledger independently matches the
separate timestamp-based replay. Source scope is 364 groups from 48 frozen
SANA operators and 288 LTX calls; no new model or complete trajectory runs.
LTX context rows are its four sampled tokens at one K group, not K groups of
one token. SANA planes remain separate. Every context begins cold.

The existing FP32 result-cache screen is an earlier weak control. This study
adds INT16 storage, bounded signed magnitude-two coefficients and minimum-
degree bypass. Maximum degree8/coefficient2/W8 gives |correction|<=2048;
INT16 storage is arithmetically sufficient. The reference counts hypothetical
cache transactions and does not implement a cache datapath or measure timing.

Approximately matched controls retain 4 FP32 results (2,112B), 8 INT16 results
(2,176B), or 16 W8 rows (2,080B), including declared tags. All fills/readbacks,
comparisons and maximum live state are retained. The representative active
N128 bank assumption does not inspect actual weight zeros or convolution
support; counts are not full-operator traffic. Payload byte totals do not
prove physical energy because memory-action prices and saved arithmetic can
differ. Four sampled LTX rows cannot establish full-token-stream reuse.

The stable source run's scientific records exactly reproduce the initial
local screen after atomic source/test separation. Both local reports remain;
only the final identical numerical records are archived here.
Numerical work uses200MiB/no swap/one CPU and a live2.5GiB host-space guard.
The stable run has zero OOM/cap events; its memory peak is152,285,184B including
page cache. Read the [interpretation](../../2026-12-07-narrow-carry-cache.md)
before treating any avoided vector operations as a useful optimization.
