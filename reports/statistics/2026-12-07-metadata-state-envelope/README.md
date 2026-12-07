# Encoded exponent feedback: functional replay and header placement

[index.json](index.json) preserves five complete statistical payloads: the
twelve-call producer, independent audit, both placement ledgers and verification.
[evidence.json](evidence.json) binds 54 executed script versions, sixteen test
files, the final 78-test log and guarded-run resources. The earlier descriptor-
only ledger is retained as a lower-bound control; the accepted placement ledger
also charges eight separate weight-bound bytes per context. Two ledger source
versions are preserved separately. No new model/tensor copies are added.

Producer: clean `0f5b283a64314124224bde2b64c1bd219d9de83b`.
Independent audit and first ledger: clean `e2ee8f6d1c5d5b575067d36efa6dd59a4e8412a5`.
Accepted ledger: clean `2e511206d7731cf38d21e1b277bc4f1a1b4b2c98`.
Hardlinked inputs are immutable; use fresh output directories for reruns.

Restore the pinned parent data and run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 --early-partial-storage --state-bound-source metadata \
    --compare results/bounded-ltx-early-storage-20261207/report.json \
    --output results/fresh-metadata-envelope
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-metadata-envelope/report.json \
    --output results/fresh-metadata-envelope-audit
.venv/bin/python scripts/partial_capacity_ledger.py \
    --source results/bounded-ltx-affine9-full12-20261207/report.json \
    --compare-header-placement --output results/fresh-header-placement
```

The independent audit derives envelopes numerically rather than importing
producer bit-field helpers. All 196,608 new output words and 14,976 header/
prefix records match. Final hashes and quality metrics exactly equal the
[previous decoded-old-state variant](../2026-12-07-early-partial-header/README.md).
All original projection call dictionaries remain exact. This run does not
recompute the four optional endpoint stored-state comparator trajectories;
those controls remain in the preceding immutable evidence.

Producer/audit run with 200MiB memory, no swap, one CPU and a live 2.5GiB host-
space guard. VmHWM is 184,096/111,144KiB, cgroup cap reclaim occurs and OOM
counts remain zero. These host measurements are not chip timing. Four sampled
rows per call do not prove full-model quality or native M256 execution.

The [report](../../2026-12-07-metadata-state-envelope.md) retains the ordinary-
FP16 control, narrow-observer/header costs, unknown commit/path services and the
inline-header capacity loss. No physical energy or practical superiority is
claimed; the scale-only branch is parked pending a real range/service need.
