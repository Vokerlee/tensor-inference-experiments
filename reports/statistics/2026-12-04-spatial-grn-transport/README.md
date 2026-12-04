# Early spatial representations across GRN

Three complete reports preserve eighteen native pre-GRN operands,144 local
representation controls and an independent fresh-source replay. All39 logical
attachments retain18 original-source/parameter/norm NPZ files,18 statistics/
certificate NPZ files and three logs. Immutable local attachments use hardlinks;
no second checkpoint, full checkout or redundant native-output tensor is copied.

## Captured arithmetic and scope

Capture and probe ran clean public402f36d32617b04c5ba57fc75b487d6400006ebb.
Independent replay ran cleanfaeb15d6446107f74e99da338cfe7114e5980539.
The existing pinned ConvNeXtV2 Tiny and one previously used Imagenette image
supply all eighteen native GRNs at224px. Hooked/unhooked/parent logits are
byte-identical; the existing native receiver source also matches exactly.
No quantized full-model trajectory or new population-quality result is provided.

Each original X, gamma, beta and current norm/normalized-norm vector is retained.
Native GRN outputs are retained by identities and reproduced from the pinned
framework during both the probe and audit. The installed GRN source hash is
recorded. Reference identities can diagnose framework/CPU arithmetic drift;
no universal cross-device bit-identity promise is made.

Complete4x4 blocks use an orthogonal spatial Haar basis; real incomplete edges
use identity. The transformed constant bias is4*beta at each LL coordinate,
zero at detail coordinates and beta at real edges. Original norms are gathered
before destructive compression. They are NOT recomputed from lossy values.

Controls include raw BF16/5/6/8, basis BF16/8 and early joint0/4/6/8 with t4/t6
squared-error budgets. These budgets concern the pre-GRN fine8 source. They do
not guarantee post-GRN error, receiving error or final neural quality. No label,
calibration data, extra receiving product or future input selects the modes.

Independent replay checks all144 local output identities and row/channel error
arrays, checkpoint gamma/beta, binary coding, format costs and1888 omitted-row
survival checks. It independently rebuilds1638 source-error certificates from
the original captured values before checking price brackets and budgets.
It imports neither the selector, basis producer nor probe. The installed GRN
remains the pinned native arithmetic reference.

## Reproduce

The reports retain all exact paths/hashes. Restore this capsule and its existing
[native224 parent](../2026-12-04-spatial-precision/README.md) to recorded paths.
Use fresh output directories and clean committed source:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-grn-transport
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-grn-transport --restore /tmp/spatial-grn-restored
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_grn_transport.py --capture results/spatial-grn-native224-20261204/report.json --output results/grn-transport-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_grn_transport.py --capture results/spatial-grn-native224-20261204/report.json --probe results/grn-transport-replay/report.json --output results/grn-transport-replay-audit
```

A fresh native capture additionally needs the already pinned cached checkpoint,
original image with recorded SHA256, HF_HUB_OFFLINE=1 and
`scripts/capture_vision_grn.py --image ... --native-parent ... --output ...`.
The audit checks gamma/beta against that pinned local checkpoint without loading
a full model. No automatic download is performed. Probe replay needs the retained
operands and pinned framework, not another native network forward.

## Limits and resources

45 primitive/budget/framework cases pass;20 independent arithmetic/framework/
certificate cases pass (the suites overlap). The independent Haar helper is
checked against a literal orthogonal matrix; scalar moment tests include true
K257 tails and asymmetric clipping at both signed extremes.

Capture/probe were sequential under1700/1400MiB limits, zero swap and two CPUs;
actual process RSS904700/921220KiB. Independent replay used1500/1200MiB and peaked
900832KiB. No GPU, new weights or dataset download was used.

The local cases start from the same native inputs; they do not compose into a
modified full network. Summed local errors are not network-output errors, and
summed stored source sizes are not peak simultaneous buffer memory. Real producer
order/global barriers, encoder scratch, stage traffic, requantization after
channel gains, inverse arithmetic, banks and ISA costs remain unimplemented.
Generic normalization invariance and wavelet compression are established ideas;
this capsule does not demonstrate novelty, target speed or energy.
