# Actual integer GRN gain placement and strong post-normalization controls

Four complete reports preserve216 early-source integer receivers,54 post-GRN
controls and independent replay of every output.41 logical attachments retain
36 per-operator NPZ files, four logs and one grouped-gain analytical census.
No checkpoint, native source or full output tensor is redundantly copied;
immutable local attachments use hardlinks. The existing
[early GRN parent capsule](../2026-12-04-spatial-grn-transport/README.md)
retains all native X, gamma/beta/current norms and source-mode certificates.

## Arithmetic and provenance

Gain comparison/audit ran clean publiccf049aeadd80f5921d31fefc163b8108ae54f964;
post-normalization comparison/audit ran clean59df6a96993e227f7ec3775ddbacec1a68023e91.
All18 operands come from one previously used native224 image, not independent
samples or a coherent changed network. Fixed W8 and local reference output
identities match between both studies. Parent native identities are reproduced.

Early source policies are raw5/6/8,basis8 and unchanged joint0/4/6/8 t4/t6.
No receiving result or label selects these modes. Original current GRN norm
statistics are preserved; source coding occurs before the global barrier.
Gain arithmetic is explicitly FP32 1+gamma*n. Static W8 uses symmetric per-output/
K256 codes and upward FP32 steps. Weight-side gains REALLY prepare/requantize
this fixed W8, while activation-side gains REALLY requantize retained source
rows. Both execute CPU INT8/INT32 products with ordered grouped FP32 rescaling.
A fixed beta projection uses the ORIGINAL reconstructed W8 and is prepared
once. It and the receiver bias are added after any spatial inverse, not through
dynamically modulated weights. No extra runtime product chooses the policy.

Strong post5/6/8 controls retain BF16 X across the barrier, preserving the SAME
original norm statistics gathered before retention, then apply ordered native
GRN and direct current post-normalization quantization. GRN beta is already
inside these activations; only the receiver bias follows their integer product.
Real implementations may fuse this final normalization/encoding with matrix
consumption. Potential post-norm storage counts are not mandatory spills.

Independent auditors import neither producer encoding/weight helpers nor the
Torch integer oracle. Fresh POT source codes, upward FP32 weight steps, prepared
weights, actual operand/output hashes and all saved row/channel errors replay
exactly. NumPy FP64 dots on K256 integer operands are exact; scale operations are
then explicitly FP32. Retained BF16 is independently rebuilt by integer RNE.
The pinned framework owns native GRN/dense floating references and bias projection.

The grouped-gain census is a separate FP64 closed-form diagnostic using existing
gamma/current normalized norms and original channel norms. Each K256 constant
minimizes sum g_c^2(a_c-t)^2. All18 constants, source residual energies and ranges
are retained. It is not a receiving-output, network-quality or hardware result.

## Reproduce

Restore the parent capsule to its recorded paths and use the pinned already-
cached checkpoint from its metadata. No automatic download is performed. Restore
this capsule separately when replaying its saved artifacts. Use fresh outputs:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-grn-gain-placement
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-grn-gain-placement --restore /tmp/grn-gain-restored
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_gain_placement.py --capture results/spatial-grn-native224-20261204/report.json --transport results/spatial-grn-transport-20261204/report.json --output results/grn-gain-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_grn_gain_placement.py --capture results/spatial-grn-native224-20261204/report.json --transport results/spatial-grn-transport-20261204/report.json --candidate results/grn-gain-replay/report.json --output results/grn-gain-replay-audit
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_post_baselines.py --capture results/spatial-grn-native224-20261204/report.json --output results/grn-post-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_grn_post_baselines.py --capture results/spatial-grn-native224-20261204/report.json --candidate results/grn-post-replay/report.json --output results/grn-post-replay-audit
```

The analytical census is reproducible directly from each captured NPZ in FP64:
a=1+gamma*n; e=g*g; for each real K256 group set t=sum(e*a)/sum(e), or1 if the
denominator is zero. Sum e*(a-t)^2 and e*a^2 globally; their square-root ratio
is the recorded source gain-approximation error. It uses no receiver weights.

## Limits and resources

26 affected primitive/evidence tests pass, including the installed-framework
handoff with all15 early/post receivers on a synthetic fixture. Scientific
jobs ran sequentially under1700/1400MiB limits, zero swap and two CPU cores.
Gain comparison/audit process RSS876424/875248KiB; post controls809100/811860KiB.
No GPU, new weights or dataset download was used.

The evidence does not establish a quality-matched whole-model policy, changed
classifier accuracy, generic normalization invariance novelty, target cycles or
energy. Source-volume sums differ from peak memory and physical transfers.
Current weight range/recoding/programming, producer buffering/ports, static
weight reuse, source decoding and final inverse remain costs to evaluate.
