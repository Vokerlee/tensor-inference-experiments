# Shared affine source portability evidence

[index.json](index.json) contains the complete336-entry source comparison,
independent364-group audit and verification summary. [evidence.json](evidence.json)
binds executed sources, actual run log, two source preflights and four rejected
negative controls. Captured tensors, receiving weights and outputs are not copied.

Numeric source is clean public `f472577b93e19d2f72e8b1b4267a3eaee43f5e5e`.
The200MiB/no swap/one CPU run peaks at91,640KiB without Torch/model construction.
Every original source hash and affine8 code/scale/error matches, including the
original matrix-transform positive-zero convention in SANA. The first sparse
transform preflight had18 sign-of-zero hash differences; both preflights remain
visible. This is not a changed nonzero arithmetic graph.

Restore original hashed source containers, then use fresh destinations:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_shared_affine_portability.py \
    --source results/source-extension-cross-model-20261206/report.json \
    --output results/fresh-shared-affine-portability
```

Run `audit_shared_affine_portability.py --source .../report.json --output
results/fresh-shared-affine-portability-audit` for direct-query/work verification.
It calls no carrier, encoder, selector or receiving product. Additional old
format errors are inherited comparator records, not newly reproduced kernels.

These are48 old SANA source operators and288 sampled LTX projection calls at
three nonconsecutive steps of one trajectory. No final neural quality, next-step
predictor, receiving error, physical traffic, cycles, energy or novelty claim
follows. The unchanged degree4 policy has unfavorable cohorts retained.
All hardlinked evidence is immutable; new runs require new directories.
