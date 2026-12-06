# Matched microscale source controls on SANA and LTX

The complete source report covers 336 captured calls/groups: 48 SANA post-F2
operators on two exploratory inputs and 288 LTX projection calls at three steps
of one existing video trajectory. Seven fixed formats see identical sources.
The 6.93MB capsule retains 336 compact per-row error containers, all counters,
cohort summaries, logs and an artifact-consistency check. Immutable attachments
use local hardlinks; no source tensor or checkpoint copy was added.

## Reproduction

Run from clean public75b37c39d8c394aab54a17bdf2718b13addf1543 with the existing
requirements-modern-models.txt environment, pinned engine submodule and restored
parent source containers. The parent report and every source are hash-bound;
all reconstructed source identities must match the preceding capture. Original
captures remain regenerable inputs, not duplicated in this capsule.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_microscale_sources.py --parent results/source-extension-cross-model-20261206/report.json --output results/microscale-source-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-microscale-generative-source
```

The job used CPUQuota200%, MemoryMax1800M, MemoryHigh1500M, MemorySwapMax0 and
no model downloads. Peak RSS was717200KiB. Stored row errors/reference energies,
attachment hashes, historical source blobs, factor totals and layout formulas
were checked separately. This check is not a second quantizer implementation
or receiving replay; small directed tests cover source semantics.

## Scope

These are ideal source-reconstruction errors, not receiving, image or video
quality. SANA post-transform coefficients and LTX native BF16-exact projection
rows are distinct observation locations. Free FP32-scale G32 E2M1 is a stronger
format-quality control, with more scale bytes and no assumed exact K256 INT8
embedding. Its engine reference reconstructs in FP32; other formats' ideal
code*step decoding uses binary64 for error evaluation. Proposed source layouts
are inventories, not packets, target cycles or energy. No fitted layer schedule
or activation calibration is introduced.
