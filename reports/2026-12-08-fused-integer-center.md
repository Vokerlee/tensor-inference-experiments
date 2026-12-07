# Complement restoration can reuse the ordinary integer-center correction

An opt-in receiver control removes the separate SUMW restoration of complemented
HIGH rows without changing codes, matrix work, scales or outputs. All 816 frozen
projection outputs across SANA and LTX match their previous identities. Two full
SANA trajectories also retain every recorded source/grid/output and final latent.
This is a stronger exact algebraic control, not a new quantization principle or
a measured accelerator-energy result.

## Arithmetic and decision boundary

For one encoded activation, write q = l + 256h + c, where signed-byte LOW
l is in [−128,127], binary HIGH h is 0 or 1, and the prepared integer center
c is in [−383,128]. A row-level flag b selects the existing complement route.
The identical value is l + 256(h−b) + (c+256b).

For b=1, sparse receiving sums the negative exceptional weight rows, then folds
the missing constant into c+256. The existing affine-center correction uses the
prepared weight-column sum SUMW. It therefore supplies the constant without a
separate HIGH += SUMW operation. The center adjustment occurs once per current
source context and is reused across N panels; no receiving product selects it.

For signed-byte weights and K≤256, the LOW/residual prefix and adjusted-center
term have absolute bounds no greater than 384×128×256. The completed dot has
bound 511×128×256 = 16,744,448. Both are below 2^24, so all these integer results
remain exactly representable in FP32 under the declared integer-dot contract.
Source and weight scales follow in the unchanged order. CPU/CUDA tests include
extreme centers/weights, short K tails, all-one HIGH, source reuse and rejection
of invalid center domains.

Floating-offset mean epilogues remain unfused. Moving their SUMW restoration
through general floating multiplications would change the rounding contract.
The receiver explicitly avoids that substitution, and direct misuse is rejected.

## Matched action counts

The table uses ordinary A9 and fixed sparse limit 4. Frozen SANA covers all 56
saved calls, their 16 sampled rows and all 1,152 outputs. Frozen LTX covers 12
selected calls, all 256 source rows/full K and the original first N128 panel.
The full SANA trajectory covers all 1,024 source rows of each of its 56 calls.

| Scope | Removed additional complement additions / SUMW vector uses | Source center scalar updates | LOW / dense HIGH vectors, unchanged | Sparse weight-row reads, unchanged |
|---|---:|---:|---:|---:|
| Frozen SANA | 9,513 | 1,057 | 96,768 / 77,085 | 44,559 |
| Frozen LTX | 226 | 226 | 122,880 / 59,364 | 136,992 |
| Complete SANA, two steps | 588,204 | 65,356 | 6,193,152 / 4,998,681 | 2,725,479 |

The original ordinary affine-center correction remains: 6,193,152 vector uses
in the full trace. Prepared SUMW storage and sparse weight gathers remain paid.
Removing an additional vector use does not prove a separate physical SRAM read
was previously necessary. The current Torch reference retains a separate FP32
center vector for affected contexts, at most 512 bytes for M128. Summed reference
allocations are 29,312B, 5,120B and 2,652,160B for the three scopes above;
these totals are not simultaneous buffer occupancy. An in-place packed center
header is a possible distinct implementation, not an implemented saving here.

The FP32-range/valid-mean full trajectory is unchanged but saves zero restoration
operations through this integer fusion: its floating epilogue keeps the original
path. It still uses 4,997,511 dense HIGH vectors and 2,729,214 sparse W-row reads.
Its unchanged final latent error is 2.4225%, versus ordinary A9's 2.7996%.

These are vector/scalar service differences, not chip clocks, synthesized area
or whole-inference energy. The prior 9.64–9.65% array-vector reductions belong
to sparse routing and do not increase through this fusion. The new
[decoded-image evidence](2026-12-08-sana-decoded-quality.md) measured the original
sparse paths; this follow-up proves final-latent identity to them, without a
second decoder or new image-quality population experiment.

## Audit, resources and reproduction

The separate JSON auditor imports no numerical receiver. It compares all old
output/grid fields and action counters, allowing only the declared restoration
changes, source-center work and explicit instrumentation. It checks 17,104,896
frozen FP32 words through recorded identities and every full-trajectory metric.
Four altered-action/source-counter checks are rejected. Historical frozen
parents predate the already-merged host gather-batch counter; that diagnostic
is retained separately and is not attributed to this fusion. The initial strict
audit rejection and corrected reading remain in the resource record.

The [five-payload capsule](statistics/2026-12-08-fused-integer-center/README.md)
retains both frozen runs, the full two-mode trajectory, cost audit and resources.
Sources `01a91f22` / `68340db0` implement and exercise the control; audit source
`6e3fa521` verifies its counters. All 369 combined tests pass; Ruff passes on
changed Python files. Torch runs use 3GiB/no swap/live 4GiB Windows-space guards;
JSON audits use 200MiB/no swap. There are zero OOM events, with cache-cap reclaim
in the full trajectory. No new models or tensor/image archives are created.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_sparse_high_receivers.py --network sana --fuse-integer-center --output results/fused-center-sana-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_sparse_high_receivers.py --network ltx --fuse-integer-center --output results/fused-center-ltx-replay
```

Use the pinned cached inputs/weights and bounded process limits. The trajectory
CLI supports the same flag with `--sparse-limit 4` and historical evidence.
Keep the fused ordinary path among strong comparators in future cost studies;
the floating-offset path has a separate arithmetic contract.
