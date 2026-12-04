# Current affine and strong symmetric source controls

One complete report preserves 18 native operands with ten matched source modes.
Every mode has its actual packed codes/headers, per-row source error/energy,
current-gain diagnostic error/energy and maximum errors in a separate NPZ.
Code and reconstructed-value hashes, complete histograms and byte sizes are
recorded. The archive has 180 numerical containers and one execution log.
Original native tensors and checkpoints are regenerable parents, not duplicated.

POT and upward FP32 scales compare symmetric4/5/6 with affine4. Affine offsets
use current min/max within128/256 cells, sharing one scale per physical K256.
Constant cells preserve their original FP32 constant without subtract/add
cancellation. Padded receiver lanes never affect valid source ranges. These
are established asymmetric quantization controls, not new quantization algebra.

Reconstructed values use FP32 multiply/add. Accurate per-cell range differences
are reference work; a cheap conservative hardware observer remains separate.
Applying the original current GRN gain to source errors is only a fixed-statistic
source diagnostic, not receiving error, a task bound or a controller signal.
Actual integer products and full modified networks are outside this run.

The payload counter includes stored code bits, scale headers and affine offsets.
It excludes alignment, directories, ports, producer readiness queues and physical
transaction sizes; older64B-plane-aligned byte tables are not identical layouts.
Actual affine inputs need reconstruction or charged weight-sum corrections.
No code width implies fewer matrix issue vectors or target energy savings.

Source48c361a0 and script hashes pin the producer. With the existing native
capture restored, reproduce from a clean source revision:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-affine-source-controls
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_affine_source.py --capture results/spatial-grn-native224-20261204/report.json --output results/grn-affine-source-rerun
```

The local source/packing suite passed19 tests. The scientific job was sequential,
two CPU cores, MemoryMax1800/High1500MiB and zero swap; peak process RSS157228KiB.
No GPU, new weights or dataset download was used. Source error alone is not a
basis for a network-quality or hardware-efficiency claim.
