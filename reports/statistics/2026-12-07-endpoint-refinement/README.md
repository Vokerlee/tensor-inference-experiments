# Endpoint-coded shared-refinement source screen

[index.json](index.json) preserves the complete 336-entry source screen and
verification/pooling summary. [evidence.json](evidence.json) binds 36 executed
script snapshots, the seven-test source/log, five rejected representation
corruptions, and the bounded-run guard/profile records. Original source tensors
remain in their existing hashed campaigns; no tensor or model is copied here.

Numerical source is clean public
`f784271039bd064e06f21bf1ec0df86f28e7ad41`. Original shared-control identities
reproduce, and independently written direct equations verify all selected
queries, formats, centers, steps and LOW/HIGH words for 29,687,808 source values.
The seven-test file adds five follow-up corruption checks to the two original
encoder/integer-product tests; its exact snapshot is preserved.

Restore the parent portability campaign and its hashed captures, then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_endpoint_affine_refinement.py \
    --source results/shared-affine-portability-20261207/report.json \
    --output results/fresh-endpoint-refinement
```

The actual run uses 200MiB/no swap/one CPU, a live 2.5GiB host-headroom guard,
VmHWM81,756KiB, cgroup memory.max/peak209,715,200 bytes including page cache,
zero OOM events and minimum Windows headroom2,949,488,640 bytes.

This reduced-endpoint version explicitly charges integer endpoint reductions
on all rows and an extra carrier read/tail-count pass on deferred rows. These
are proposed work counts, not a physical schedule or energy measurement.
A header-derived alternative is unimplemented and unverified in this capsule.
Results are source-only: no receiving projection, changed neural trajectory,
quality target or hardware deployment is established. Hardlinked evidence
is immutable; reruns need fresh destinations.
