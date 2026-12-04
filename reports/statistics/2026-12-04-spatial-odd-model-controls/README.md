# Whole-model direct 4/5/7-bit controls

Four complete reports preserve two full-network campaigns, their independent
artifact audit and a matched quality/cost comparison with earlier adaptive
trajectories. Nineteen logical attachments have seventeen distinct payloads:
all logits, labels, modes, prepared W8 arrays, progress, logs, CSV, prespecified
parameters and parent-identity checks. Immutable local attachments use hardlinks;
four identical result containers also reuse existing local storage. No model
checkpoint, dataset or full checkout was downloaded or copied.

## Inputs and arithmetic

All scientific drivers ran clean public source
`fcd6e6f77bb38d250460cf2ed647260ba20d5747` (PR947–948). The model is the pinned
ConvNeXtV2 Tiny checkpoint, native 224 px preprocessing, original 1000-class head
and all eighteen MLP-output projections. Those projections account for 46.7037%
of mathematical matrix/convolution MACs, not an observed energy fraction.

The 100-input set uses ten/class at offset 30; the 200-input set uses twenty/class
at offset 50. Both were already used in earlier experiments. Their hash
intersection is zero, but they are not new untouched holdouts for these controls.
Original/processed inputs, checkpoint, geometry, prepared-weight descriptors and
native output arrays match the earlier reports exactly. Native outputs also
match before and after the new wrappers run.

Each campaign runs native, POT4, POT5 and POT7. Non-native paths use current
row/K256 binary scales, fixed W8, actual CPU INT8 dots/INT32 partials, FP32
weight-step multiplication, binary activation rescaling and ordered K-group
addition. Bias follows the product. No extra matrix product selects precision.
Other network operations keep native FP32 behavior. The folding flag is retained
for compatibility; direct paths contain no inverse transformation.

## Reproduce

Verify this capsule and restore into a fresh directory:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-odd-model-controls
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-odd-model-controls --restore /tmp/spatial-odd-restored
```

Numerical replay requires the already pinned checkpoint and Imagenette cache,
with no network access. Use clean committed source and fresh output directories:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --cases native pot4 pot5 pot7 --product-oracle cpu-int8 --fold-inverse-normalization --output results/odd-replay100
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 20 --sample-offset-per-class 50 --cases native pot4 pot5 pot7 --product-oracle cpu-int8 --fold-inverse-normalization --output results/odd-replay200
.venv/bin/python scripts/audit_spatial_precision_vision.py --campaign results/odd-replay100 results/odd-replay200 --output results/odd-replay-audit
```

The 17-row comparison also depends on the earlier
[integer](../2026-12-04-spatial-integer-resources/README.md),
[ordering development](../2026-12-04-spatial-order-development/README.md) and
[ordering200](../2026-12-04-spatial-order-holdout/README.md) capsules. Restore
their original `results/...` paths before invoking `compare_spatial_orders.py`.
Its archived report lists every exact parent path and SHA256; the CSV preserves
the derived table. The new comparison adds paired gains/losses versus POT5
without changing legacy comparisons that lack that baseline.

## Verification and limits

Independent artifact checks cover 16200 selected calls and 25952256 prepared W8
codes. They rederive weights, metrics, modes, shapes and arithmetic/work
inventories; they do not independently reconstruct every hidden activation or
rerun the full model. Fifteen wrapper/quantizer tests, one paired-logit test and
eleven packet tests pass. The latter exhaust all signed 5/7-bit payload codes,
including short-tail padding rejection, without claiming a complete packed
network replay.

Direct payloads would unpack into INT8. Their code-bit counts do not imply
5/7-bit multiplier throughput, narrower array links, actual memory transactions
or hardware energy. All source/decoder/bank/port and inverse costs remain
separate. Equal correct counts do not imply identical predictions, population
accuracy equivalence or preserved generation quality. Mean output error does
not determine per-input classification correctness.

Both model runs used 1800 MiB caps, 1500 MiB high limits, zero swap and two CPUs;
actual process peaks were 1018572/1200556 KiB. The artifact/comparison wrapper used
1400/1100 MiB limits and zero swap. CPU runtime is not target runtime.
