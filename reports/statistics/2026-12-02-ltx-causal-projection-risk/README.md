# LTX current-input projection bounds — 2026-12-02

This capsule preserves a native LTX-Video0.9.7-dev generation trajectory,
sampled projection operands and independently replayed local precision bounds.
It does not execute a quantized complete generator; those separate experiments
must evaluate the final effect of changing these operands.

The checkpoint revision is `2101082f5eb5540770a2df43747feadb6f69b889`.
The native input is a red-teapot prompt with an empty negative prompt,128 text
tokens,9 frames at256×256,50 Euler denoising steps, guidance3 and seed247019.
Positive/negative text encoding and all50 native trajectory states repeat byte
for byte. Native hook captures cover all48 blocks' self-attention and FFN output
projections at steps0,24,49:288 calls, four evenly spaced rows each. Full input
shapes, output rows, carried residuals, gates and checkpoint identities remain
available; sampled rows are not a representative activation dataset.

## Numerical contract

Fixed W8/POT weight preparation uses checkpoint values only. Current source
ranges determine per-row K256 activation scales. The current gate and carried
residual are observed before the receiving multiplication. No labels, future
products or offline activation calibration enter the precision decision.
Extra FP64 products are research references used to measure errors.

The stochastic bound uses a row failure budget of2^-10 divided among N128
output panels, with a bias allowance for16-bit probability thresholds. The
deterministic control uses the actual RNE source-error norm and prepared weight
norms. These are different contracts; acceptance counts do not compare measured
rounding accuracy or certify final-network quality.

| Residual-relative norm budget | Stochastic panels accepted | Deterministic panels accepted |
|---|---:|---:|
| 1% | 8,101 /36,864 | 107 /36,864 |
| 2% | 17,005 /36,864 | 3,037 /36,864 |
| 5% | 30,941 /36,864 | 14,192 /36,864 |
| 10% | 35,426 /36,864 | 20,892 /36,864 |

Bounds concern ideal local linear contributions before receiving arithmetic and
stores. Weight error, bias/store rounding, subsequent network propagation,
observer precision and final task quality remain separate. Eight realizations
cannot validate a rare failure probability. Actual PRNG independence and a
finite target-hardware implementation are not established by replay.

## Preservation and reproduction

Six complete reports are losslessly compressed in `index.json`. `evidence.json`
maps1,175 logical attachments to byte-preserved files, deduplicating identical
discovery and portable probe containers. No model weights are included. Restore
the capsule into a new directory:

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-02-ltx-causal-projection-risk \
    --restore results/ltx-projection-restored
```

Use the restored native capture as `--capture` for
`scripts/probe_ltx_projection.py`, and supply its new output to
`scripts/audit_ltx_projection.py`. Both accept an optional explicit local
checkpoint directory; otherwise they use the pinned existing cache. No model
download is performed. New reports record their own source revision and hashes;
their timestamps/provenance need not equal discovery reports.

The complete portable probe reproduces all384 discovery NPZ containers byte
for byte. Its independent replay checks96 weights,288 calls,1,152 sampled rows,
2,304 stochastic realizations,94,371,840 source-code values and37,748,736
projection values. It also reproduces every code from its declared RNG
coordinates. Torch/safetensors only read and losslessly widen checkpoint BF16
data; numerical reconstruction uses NumPy and independent reference formulas.

`owned-sources` retains the exact executed discovery scripts as provenance,
including their original directory assumptions. Use the explicit-argument
scripts for new experiments. Original and portable logs and the byte-regression
check are retained. The separate native-producer check now matches the complete prompt container
and all390 native capture containers byte for byte. Additional checks retain
these portable reports, their executed comparison source and a fresh-restoration
numerical audit. Attachment names in these check reports refer to the matching
canonical native/probe datasets, rather than additional copies of their arrays.

FP64 metadata and logical precision decisions do not establish SRAM traffic,
RNG throughput, target speed or energy. INT8 K256/N128 is a proposed mode;
available FP8 geometry alone does not establish support for it.

The immutable `snapshot/ltx-portable-row-risk-v1-2026-12-02` source ref preserves
the executed portable scripts and all source commits named by these reports.
