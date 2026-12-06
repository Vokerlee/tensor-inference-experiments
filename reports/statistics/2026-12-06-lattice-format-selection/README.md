# Live integer format selection: complete-model evidence

Three complete runs preserve a ten-image pilot and two disjoint100-image sets,
with logits/labels, per-layer counts, matched controls and two artifact audits.
The pilot overlaps the first100; both100 sets are reused exploratory inputs.
The capsule is2.65MB. Local attachments use hardlinks; no model/source copy is
stored. The initial incomplete harness run is retained separately and contributes
no new-policy scientific result.

## Reproduction

All complete model runs and audits use clean public source
329b894b0199a89529f9007cc08e617e3d87b7c1. Existing requirements-modern-models.txt,
pinned engine submodule, cached ConvNeXtV2 and Imagenette are required. No model
is downloaded. From this clean revision and fresh output directories:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lattice_format_vision.py --per-class 1 --sample-offset-per-class 30 --cases native uniform5 linear5 integer-fp4-m10 lattice-proxy lattice-certified --output results/lattice-pilot-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lattice_format_vision.py --per-class 10 --sample-offset-per-class 30 --cases native lattice-proxy lattice-certified --output results/lattice100-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_lattice_format_vision.py --per-class 10 --sample-offset-per-class 50 --cases native lattice-proxy lattice-certified --output results/lattice-followup100-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/lattice-pilot-replay --output results/lattice-pilot-audit-replay
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/lattice100-replay results/lattice-followup100-replay --output results/lattice-full-audit-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-lattice-format-selection
```

Jobs were sequential under CPUQuota200%, MemoryMax1800M, MemoryHigh1500M and
MemorySwapMax0; the runner guards at least4GiB Windows-host free space. Earlier
[integer4/linear5 controls](../2026-12-06-integer-microscale-vision/README.md)
have identical processed inputs, checkpoint, W8 and native output bytes. Three
old pilot controls also match their earlier outputs.

## Limits and failure record

The proxy uses an integer approximation to source SSE. The conservative rule
bounds true ideal source SSE against POT5 only, not receiving/network error or
nonbinary linear5. Three original-source encodings, small-integer score work and
mode bytes are charged; there is one receiving INT8 product per K256 group.
Factor/clipping diagnostics cover the complete FP4 trial, not only selected
FP4 groups. Proposed layout bytes are not emitted packets, physical traffic,
target cycles or energy. CPU timing has no target-hardware interpretation.

The first run used9f9138d58dae4382d1e70d1d39b3e191f3431765 and failed when an
adapter rejected the integer4 control. No new gate executed. Its partial report,
log and failed state are retained. The corrected adapter has four regression
checks; neither gate, threshold nor input selection changed before the retry.
