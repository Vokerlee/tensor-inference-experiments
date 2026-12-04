# Joint source-row and precision allocation

Six reports preserve four complete model trajectories, their independent artifact
audit and a 33-row matched comparison with earlier baselines. All 37 logical
attachments are retained: outputs, labels, modes, error planes, price brackets,
work traces, prepared W8 values, progress, logs, CSV, prespecification and parent
identity checks. Identical containers share immutable local hardlinks.

## Arithmetic and decisions

Scientific drivers and audits ran clean public source
`be09fd7101595efa482c56ac0760e7803a09441d` (PR953–957). The model is the pinned
ConvNeXtV2 Tiny, native 224px preprocessing, original 1000-class head and eighteen
MLP-output projections. Those projections account for 46.7037% of mathematical
matrix/convolution MACs, not measured energy. Other operations remain native FP32.

The 100 inputs use ten/class at offset30; the 200 use twenty/class at offset50.
Both sets were already used previously. They have no input-hash intersection
but are not fresh untouched holdouts. Checkpoint, processed inputs, geometry,
W8 descriptors and native output tensors match earlier direct-bit controls.
Original outputs are also restored after each campaign.

Modes 0/4/6/8 share a current fine8 source reference. Directed integer upper
error and lower norm bounds give a local squared-error budget of norm/2**t,
t=4 or6. Each retained row costs ceil(K*b/8)+2*ceil(K/256)+mu byte-equivalent
units, where K is input channels, b the selected bit width and mu is0 or1536.
Zero rows cost0. These fixed illustrative prices are not energy measurements
or fitted network policies. Integer Lagrangian search and feasible boundary
mixing are established controls, not asserted novel or primal-optimal solvers.

The Haar case protects its low-frequency row at8 bits; identity controls allow
all sixteen rows to change. Actual CPU INT8/INT32 K256 products use fixed W8,
FP32 weight-step multiplication, binary activation rescaling, ordered partial
addition and folded inverse normalization for Haar. Bias follows. No extra
matrix product, label or receiving output selects a source mode. A source
certificate is relative to fine8, not a network-output guarantee.

## Replay

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-joint-modes
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-joint-modes --restore /tmp/spatial-joint-restored
```

Restore into a fresh destination. Replay requires the pinned checkpoint and
Imagenette cache, clean committed source and fresh output paths. For each mu in
0/1536 and each per-class/offset pair10/30 or20/50, run:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --cases native energy-t4 energy-t6 identity-energy-t4 identity-energy-t6 --energy-allocator joint --row-penalty-bytes 0 --product-oracle cpu-int8 --fold-inverse-normalization --output results/joint-replay100-p0
```

Then use `audit_spatial_precision_vision.py --campaign ... --output ...` on all
four destinations. The comparison's exact parent paths/hashes are in its
archived report. Earlier parents restore from the
[direct-bit](../2026-12-04-spatial-odd-model-controls/README.md),
[integer](../2026-12-04-spatial-integer-resources/README.md),
[ordering100](../2026-12-04-spatial-order-development/README.md) and
[ordering200](../2026-12-04-spatial-order-holdout/README.md) capsules.
`compare_spatial_orders.py` preserves allocator and price as separate policy
identities. Its source-byte inventory is not a packed whole-network replay.

## Verification and limits

Independent artifact checks cover43200 calls,1965600 joint packets and51904512
prepared W8 codes. They rederive weights, metrics, modes, brackets, boundary
mixing and work inventories without importing the allocator/receiver. They do
not reconstruct every error plane from hidden activations or rerun inference.
Fifty-five affected unit cases pass, including dyadic reconstruction budgets,
identity/zero cases, ties, unsafe domains, corrupt traces and real integer dots.

All four model jobs used1800MiB caps,1500MiB high limits, zero swap and two CPUs;
actual process RSS peaks were1185576/1362132/1182464/1399684KiB respectively for
p0/100,p0/200,p1536/100,p1536/200. The audit/comparison job had1600/1300MiB limits.
No model/data download, training, calibration or GPU job was used.

Controller counts, matrix issues, inverse additions, code bits and source B
are distinct logical inventories. Physical links, banks, stalls, clock rates,
area and energy remain unmeasured. Equal task counts are not prediction identity
or population equivalence. CPU time is not accelerator time.
