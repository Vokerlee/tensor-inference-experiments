# Full real-row receiver state and stronger FP16/BF16 controls

Three complete reports preserve the all-row native ConvNeXtV2 capture, exact/
narrow-state numerical census and independent integer/grid audit. The matrix
is9216×768→9216×128, selecting128valid output columns from a192-column receiver.
One existing160px Imagenette image is resized to768px; this configured geometry
is not an accuracy benchmark or evidence of a native high-resolution dataset.

Native producer804cf02c831fa902f070456f3ab03954d45efe28; numerical producer
8a74090664cea8a48d180de02898646fcea79841; independent audit producer
47dea572c1dc3cedd74080e7eec71d718f21d2c5. All were clean/public at execution.
Every integer partial value and6912prefix cohorts are independently checked.

Reproduce using pinned modern-model dependencies, the existing pinned checkpoint
and the image matching the capture's SHA256:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/capture_vision_receiver.py --image /path/to/n03394916_38471.JPEG --output results/full-row-native-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_full_row_accumulator.py --capture results/full-row-native-replay/report.json --output results/full-row-state-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_full_row_accumulator.py --capture results/full-row-native-replay/report.json --evidence results/full-row-state-replay/report.json --output results/full-row-state-replay-audit
```

All native source/weights/bias/output, quantized codes/partials/scales, admission
patterns and control outputs are retained with hashes. The archive helper
verifies/restores index.json/evidence.json. Immutable raw/archived attachments
share local storage. No new weights/images/GPU run or hardware timing occurs.

The codec preserves its declared W8A8/POT reference, rather than native FP32
network arithmetic. FP16/BF16 are stronger lossy-state controls. This evidence
checks one complete panel's rows; full-policy task quality, other panels/models
and physical SRAM/encoder costs remain separate. The independent audit checks
mathematical admission and retained outputs, not serialized bank bytes.
