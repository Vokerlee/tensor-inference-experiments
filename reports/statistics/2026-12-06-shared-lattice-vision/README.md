# Complete-model shared lattice frontend evidence

The complete ten-input, six-case ConvNeXtV2 run uses public source
2fa583998997e8f5b79e054d327baffdddebe8bc with unchanged current-range observation,
quantizers and selection rules. All60000 logits and all legacy per-layer
counters match the [direct frontend pilot](../2026-12-06-lattice-format-selection/README.md).
The matching record binds both reports by SHA256. The independent artifact
audit reconstructs28016640 static W8 codes and checks1800 selected calls,
metrics, hashes and shared conversion/storage geometry. It does not replay
all hidden activations independently.

The capsule retains full counters, logits, source identities, execution log,
matching record and audit in two compressed reports and three attachments.
Attachments are hardlinked locally; no checkpoint or activation copy is added.

## Reproduction

Use the existing pinned requirements-modern-models.txt environment, engine
submodule, cached checkpoint and recorded ten Imagenette inputs. No activation
calibration or policy tuning was performed. The sample offset is30 per class;
these are reused exploratory inputs, not an untouched evaluation split.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_shared_lattice_vision.py --per-class 1 --sample-offset-per-class 30 --cases native uniform5 linear5 integer-fp4-m10 lattice-proxy lattice-certified --output results/shared-lattice-reproduction
.venv/bin/python scripts/audit_lowbit_extension_vision.py --campaign results/shared-lattice-reproduction --output results/shared-lattice-reproduction-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-shared-lattice-vision
```

The model run used MemoryMax1800M, MemoryHigh1500M, MemorySwapMax0 and two CPU
cores. CPU runtime and RSS are host diagnostics, not target performance.
The focused affected suite passed81 tests after archiving. Earlier broader
source suites are recorded separately; this is not a new whole-model benchmark.

## Interpretation

Each hybrid visits107251200 source values through one shared bit decoder,
produces214502400 integer candidate values and107251200 reference values,
then performs the existing integer score work. Legacy total_encoder_values
321753600 counts produced queries, not three physical input reads.
Logical packed10-bit carrier payload totals134064000B, while actual padded
NumPy INT16 containers total276218880B. These are accumulated counts, not
peak buffers or physical traffic. Range retention, score resources and ports
remain unimplemented hardware costs. No new rounding mode or energy claim.
