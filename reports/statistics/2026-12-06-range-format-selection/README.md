# Range-only activation format selection: complete evidence

This capsule preserves the first implementation and corrected diagnostics,
complete-model outputs, matched controls, 336-source observations, independent
source reconstruction and artifact audits. Ten compressed reports retain all
statistics. Attachments are content deduplicated and hardlinked locally;
no checkpoint or original activation tensor copy is added.

The initial source audit is retained with failed status: its codes, exponents,
errors and source-error bound pass, but 14 diagnostic records count padded
microgroups. Corrected source replay passes every independent check. The
separate failed mixed-case audit invocation is a validation request error,
not a numerical policy result. Neither failure is relabeled complete.

## Reproduction

Numerical sources are frozen at e53922549bf99c670a055d626c74fd7068bba0ee.
Use the pinned requirements-modern-models.txt environment and engine submodule.
The model experiment needs the recorded cached ConvNeXtV2 checkpoint and
Imagenette inputs. Source-only reproduction needs the original source
containers and [seven-control parent](../2026-12-06-microscale-generative-source/README.md).
The parent and every original source are hash-bound. This capsule deliberately
retains new per-row errors without copying the original activation captures.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_range_format_vision.py --per-class 10 --sample-offset-per-class 30 --cases native range-fp4-pot5 --output results/range-model-reproduction
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/range-model-reproduction --output results/range-model-reproduction-audit
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_range_format_sources.py --parent results/microscale-generative-source-20261206/report.json --output results/range-source-reproduction
.venv/bin/python scripts/audit_range_format_sources.py --campaign results/range-source-reproduction --output results/range-source-reproduction-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-range-format-selection
```

The existing archive_selective_reference_evidence.py --restore option restores
this capsule into a new output tree. Original parent captures must be restored
or regenerated separately; the archive manifests identify their exact hashes.
Execution used two CPU cores, MemoryMax1800M, MemoryHigh1500M and no swap or
model downloads. CPU timings are host diagnostics, not accelerator timings.

## Validation and scope

The affected suite passes 78 tests, including finite BF16 values in both
contained ranges, FP32 neighbors, tails, hidden-score rejection and a separate
binary64/midpoint oracle. The source audit verifies all 29,687,808 values and
per-row errors against the frozen POT5 controls. Complete-model artifact audits
check weights, output metrics and static geometry; they do not independently
reconstruct all hidden model activations.

Corrected ten-input and hundred-input outputs exactly match their initial
runs. The correction changes only fine_groups counters; inputs, codes,
exponents, byte inventories and every other old counter remain identical.
All inputs are reused exploratory samples. No new population-accuracy,
complete modified-generator quality, physical packing or energy result follows.
