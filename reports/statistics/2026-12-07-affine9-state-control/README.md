# Strong affine9 input control crossed with feedback-state formats

[index.json](index.json) preserves three complete statistical payloads: the
twelve-call crossed producer, independent original-kernel audit and verification.
[evidence.json](evidence.json) binds 51 executed scripts, eighteen test files,
passing 81/83-test logs and resource profiles. No model/tensor copies are added.
Hardlinked evidence is immutable; reruns need fresh output directories.

Producer: clean `4618cdc98cc60966ba709d74ebf5f24d81803d4e`.
Independent audit: clean `bb7bf6a7d5269f7aefebc263e9e3964d7b1dc023`.

Restore the pinned parent data and reproduce using:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 --baseline-partial-storage uniform-affine9-unsigned \
    --compare results/bounded-ltx-partial-storage-20261207/report.json \
    --output results/fresh-affine9-storage
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_crossed_storage.py \
    --source results/fresh-affine9-storage/report.json \
    --output results/fresh-affine9-storage-audit
```

The producer's optional observer consumes already-computed dense source-oracle
products. The independent audit instead uses original source encoders and
sparse-or-two-pass kernels, then independent stored-state reconstruction; it
imports neither producer storage codec nor observer. It verifies all source
identities, six full weight/prepared-bank hashes, product chains and work,
786,432 stored-policy outputs, 44,928 prefix-factor records, 15,360 exact FP32
prefixes and 7,864,320 integer words. All four storage formats fit these samples.
All original projection call dictionaries remain exact.

This completes uniform-affine9/state controls only; shared-half-step/state
replay remains pending. Four sampled rows do not establish changed complete
neural trajectories, task quality, hardware timing or energy. Signed/unsigned
I8 modes are proposed contracts; native FP8 is not an exact I8 replacement.
All extra comparator/audit products are offline validation, never controller work.

Both numerical runs use200MiB/no swap/one CPU and a live2.5GiB host-space guard.
The audit VmHWM is108,936KiB, with memory-cap reclaim and zero OOM; actual profiles
are retained. See the [report](../../2026-12-07-affine9-state-control.md) for the
stronger quality baseline and its additional HIGH-array work.
