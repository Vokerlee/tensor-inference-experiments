# Dense/sparse same-product numerical evidence

`evidence.zip` preserves every native input/output and PTX program from the
common-mask, row-dependent-mask and prespecified accumulator suites. It also
keeps the initial pre-commit harness refusal and the incorrect expanded-register
packing failure, with their actual data, sources and resource receipts. Neither
failed run is relabelled as numerical success.

The manifest maps virtual filenames to content-addressed members, so identical
inputs, sources and metadata are stored once. Executed development revisions
are explicitly mapped to byte-identical reachable public source snapshots.
No neural model, checkpoint or activation capture is included.

From the experiments root, using the existing pinned NumPy and comparable
resource limits:

```sh
python3 reports/statistics/2026-12-10-sparse-embedding/audit.py
```

The portable audit checks every member and source binding, restores only the
small owned fixture files in a temporary directory, and runs the preserved
producer-free fragment decoder and exact rational model. It replays all 667776
output words, arbitrary-row gathered operands, and prescribed witness values
without a GPU, model or download. No dtype tolerance replaces bit comparison.

The arithmetic model is the existing eight-product, 24-fractional-bit,
raw-product-exponent T-FDPA with FP32 toward-zero output. Applying it after sparse
selection is validated on the saved RTX 4070 inputs; universal hardware
equivalence and other architectures are not proved. Explicit device data buffers
stay below 8 MiB. Resource receipts use 3 GiB maximum memory, 2560 MiB high
threshold, no swap, two CPUs and a live Windows free-space floor of 4 GiB.
