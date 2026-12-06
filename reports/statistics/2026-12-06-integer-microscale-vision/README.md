# Current-source integer microscaling: complete-model evidence

Three complete model reports retain the 10-input pilot and two disjoint100-input
sets. Two artifact audits, three logits/label containers, all logs, matched
parent identities and per-case/layer counters are preserved. Attachments are
hardlinked locally; no checkpoint or activation copy is stored. The pilot is
contained in the first100; both100 sets are reused exploratory inputs, not an
untouched accuracy benchmark.

## Reproduction

All model runs used clean public source0716f4a8af52ba3a712e938d5aac5e2dde8a169b.
The strengthened artifact auditor was committed as7b21c74c688e55d8cca76765bcf266fc2de7f631
and published through PR1326. Reports record historical source hashes. Existing
requirements-modern-models.txt dependencies, cached checkpoint and Imagenette
are needed; no model download occurs.

From the appropriate clean source revision and fresh output directories:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_integer_microscale_vision.py --per-class 1 --sample-offset-per-class 30 --cases native integer-fp4-m10 integer-fp4-m10-ceil --output results/integer-micro-pilot-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_integer_microscale_vision.py --per-class 10 --sample-offset-per-class 30 --cases native integer-fp4-m10 integer-fp4-m10-ceil --output results/integer-micro100-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_integer_microscale_vision.py --per-class 10 --sample-offset-per-class 50 --cases native linear5 integer-fp4-m10 integer-fp4-m10-ceil --output results/integer-micro-followup100-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/integer-micro-pilot-replay results/integer-micro100-replay --output results/integer-micro-paired-audit-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/integer-micro-followup100-replay --output results/integer-micro-followup-audit-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-integer-microscale-vision
```

Jobs were sequential, CPUQuota200%, MemoryMax1800M, MemoryHigh1500M,
MemorySwapMax0; the model runner requires at least4GiB Windows-host free space.
The10/100 matched linear5 controls are in the
[preceding capsule](../2026-12-06-microscale-source-controls/README.md).
The second100 includes its own linear5 execution. Checkpoint, W8, processed
inputs and native output bytes match their earlier campaigns; the two 100 sets
have no common processed-input identities. All 30000 pilot logit values match
the corresponding first100 subset.

## Meaning and limits

The known E2M1/integer-scale family is applied to current G32 activation ranges
under one K256 power-of-two anchor. Both factor rules were fixed before neural
network data: nearest-even factors can clip extrema; containing factors cannot.
The actual receiver expands codes into INT8 and performs one product per K256
row/group. This is not a narrow4-bit core implementation or an energy result.

Audits check historical source blobs, W8 reconstruction, logits/metrics and
static geometry/metadata consistency, including valid versus padded tails.
They do not reconstruct every hidden activation or factor choice. Independent
small INT64, rounding and exhaustive threshold tests cover separate semantic
checks. Proposed packed-code/header bytes are inventories, not emitted packets
or measured physical traffic. Comparison, ROM, retention, decode and scale
service remain costs. CPU timing is not target timing.
