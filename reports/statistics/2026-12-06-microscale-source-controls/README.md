# Live microscale source folding and stronger direct5 controls

Seven complete reports preserve the FP4 pilot/100, direct FP32-scale5 pilot/100,
and three artifact audits. Four compact NPZ containers hold logits/labels.
Logs, matched-parent identities and derived comparisons are retained; immutable
attachments use local hardlinks. No checkpoint/source tensor copy is stored.

## Reproduction

FP4 runs used clean public8ec4b8b6120911b6e0f0a514a2115693a20a5652. Later direct5
runs used68dff1d4523253a990ad3be3f1fea1d73d80a608. Each report pins its sources;
historical source hashes are checked from immutable Git blobs. The pinned
engine codebook is reused with explicit POT scales, not its default FP32 scale.
Existing requirements-modern-models.txt dependencies, cached checkpoint and
Imagenette are required. No network download is performed.

From the appropriate clean source revision, with fresh output directories:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_microscale_vision.py --per-class 1 --sample-offset-per-class 30 --cases native weights8 uniform8 uniform6 uniform5 f4g256 f4g32-fallback8 --output results/micro-pilot-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_microscale_vision.py --per-class 10 --sample-offset-per-class 30 --cases native weights8 uniform8 uniform6 uniform5 f4g256 f4g32-fallback8 --output results/micro100-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_microscale_vision.py --per-class 1 --sample-offset-per-class 30 --cases native linear5 --output results/linear5-pilot-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_microscale_vision.py --per-class 10 --sample-offset-per-class 30 --cases native linear5 --output results/linear5-100-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/micro-pilot-replay results/micro100-replay --output results/micro-audit-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/linear5-pilot-replay results/linear5-100-replay --output results/linear5-audit-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-microscale-source-controls
```

All model/audit jobs ran sequentially under2CPUs, MemoryMax1800M,
MemoryHigh1500M and MemorySwapMax0; model driver guards4GiB Windows host space.
The original1000-class head and36MLP scope match the
[prior lowbit experiment](../2026-12-06-lowbit-extension-vision/README.md).
Five prior baseline outputs match550000 values exactly; another110000 native
values match direct5 campaigns. Original inputs, checkpoint and W8 match.

## Limits

Containing POT E2M1 is an explicit research quantizer, not complete MXFP4/NVFP4.
Source folding is known arithmetic. Actual products use expanded INT8; proposed
compressed metadata/payload sizes are not emitted packets or physical traffic.
INT8 target support, ports, decoding/observation, source retention and scale
retirement need hardware evaluation. No CPU timing is target timing or energy.

Audits check historical source hashes, W8 reconstruction, logits/metrics and
static inventory consistency. They do not independently reconstruct every
hidden input or dynamic fold decision. Separate small INT64 and source-identity
tests cover arithmetic semantics. Ten pilot images overlap the existing100;
no new holdout, training or activation calibration is introduced.
