# Full-model 4/5-bit extension controls

Five complete reports preserve the 10-input pilot, two disjoint 100-input
campaigns and two independent artifact audits. Three small NPZ containers hold
all logits/labels. Logs, the follow-up prespecification and derived comparison
are retained. Local immutable attachments use hardlinks; no weight checkpoint,
source activation or full checkout copy is retained.

## Reproduction

Use clean public producer source09cd65ec0a3e71e7488ac2e546a939c06481d2ad for the
pilot/first100; source79a837d6e7f7c2f1c624609287274f4e66819a9a adds only the
independent auditor and produced the follow-up100. All producer module hashes
are identical across campaigns. The existing pinned ConvNeXtV2 Tiny safetensors
and Imagenette2-160 validation cache are required; downloads remain disabled.
Dependencies use the existing requirements-modern-models.txt include chain.

From the experiment root, with fresh output directories:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lowbit_extension_vision.py --per-class 1 --sample-offset-per-class 30 --output results/lowbit-pilot-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lowbit_extension_vision.py --per-class 10 --sample-offset-per-class 30 --output results/lowbit100-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lowbit_extension_vision.py --per-class 10 --sample-offset-per-class 50 --output results/lowbit-followup100-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/lowbit-pilot-replay results/lowbit100-replay --output results/lowbit-initial-audit-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/lowbit100-replay results/lowbit-followup100-replay --output results/lowbit-final-audit-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-lowbit-extension-vision
```

All numerical jobs were sequential, under two CPUs, MemoryMax1800M,
MemoryHigh1500M and MemorySwapMax0; host-space guard is4GiB. Only logits,
manifests, hashes and compact per-layer aggregates are saved. Native outputs
repeat exactly after all wrappers, with original weights restored.

## Limits

Both MLP projections change, representing93.40745% of mathematical matrix/conv
MACs. All activation variants share W8 and actual CPU INT8/INT32 K256 products
with ordered FP32 scales. The reconstructed-W8-only native FP32 path is a
separate arithmetic control. Prior18-output-projection experiments have a
different scope. These images appeared in older research; disjoint current
100-input sets are not globally untouched population tests.

Audits independently reconstruct W8, verify logits/metrics and static inventory,
check80,000 identical pilot/main logit values and zero input overlap between
the two100-input sets. They do not replay all hidden activations or masks.
Proposed packet bytes are layout inventories, not emitted packets, physical
transactions, target cycles or energy. INT4/INT5 hardware modes are proposed.
