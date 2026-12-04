# Shared-zero cohorts and unified-range controls

Five JSON reports and six byte-exact attachments retain the grouped-range
census, original independent audit, unified-range census/replay and current
independent audits for both range choices. Every cohort, code, total exponent
and local receiver output is retained. The immutable raw/archive attachments
share local storage after SHA256 equality checks.

Inputs are the already archived [complete receiver capture and arithmetic
baseline](../2026-12-04-full-row-accumulator/README.md): all 9216 actual rows,
K768 and one valid N128 output panel from ConvNeXtV2 Tiny. One existing 160px
image was resized to 768px; this is not a high-resolution accuracy dataset.
Parent arrays are referenced through their existing capsule, not copied here.

The grouped producer ran from public commit c14b54f6fcf2ea4fc6b5bc7128560e1433b26aba.
The unified producer/current audits ran from public commit
a27c792f5f2a4a89bbba0e116c3b634ccd14c9af. The original audit was executed from
clean local commit 37149cdfe6ec64872448b229a302a1a2b124e7fb before its code PR;
its source hashes match the published auditor at that version. The current
auditor also rechecks the old grouped evidence without changing its results.

Reproduce after restoring the parent capsule at the paths in its index:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_shared_zero_cohorts.py --capture results/full-row-native-20261204/report.json --baseline results/full-row-state-20261204/report.json --output results/shared-zero-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_shared_zero_cohorts.py --capture results/full-row-native-20261204/report.json --baseline results/full-row-state-20261204/report.json --unified-range --output results/shared-zero-unified-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_shared_zero_cohorts.py --capture results/full-row-native-20261204/report.json --baseline results/full-row-state-20261204/report.json --evidence results/shared-zero-replay/report.json --output results/shared-zero-replay-audit
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_shared_zero_cohorts.py --capture results/full-row-native-20261204/report.json --baseline results/full-row-state-20261204/report.json --evidence results/shared-zero-unified-replay/report.json --output results/shared-zero-unified-replay-audit
```

Each current independent audit checks 21,233,664 codes, 3,538,944 outputs and
37,434 cohort records. These are replay checks on the same captured panel,
not independent images. A8 grouped output matches the older audited baseline;
new integer products are independently recomputed with INT64.

The unified producer additionally replays all packed outputs at cohort sizes
16 and 128. The complete bounded integer reduction and common binary exponent
make those outputs byte-identical to its declared unified quantized operator;
they do not match the original native model. A4/A6 use ordinary INT8 dot
oracles, not an asserted native low-bit multiplier.

Services used MemoryMax=900MiB, MemoryHigh=700MiB, MemorySwapMax=0 and
CPUQuota=200%. A failed first launch only lacked a working directory; its log
is retained and the service exited before Python or output creation. Successful
launches specify the working directory. Reported tiny systemd peak counters
are not used as process-RSS evidence. No new weights/images/GPU run occurred.

The census requires a hypothetical gathered-weight path. Packing, observers,
bank accesses, configuration changes, scale metadata, pipeline timing and
full-network quality remain outside the experiment. No energy or novelty claim.
