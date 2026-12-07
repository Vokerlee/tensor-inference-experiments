# Shared affine-normalized refinement evidence

[index.json](index.json) contains the complete twelve-operator comparison,
independent24-group audit and verification summary. [evidence.json](evidence.json)
binds executed source snapshots, focused tests, negative controls and logs.
The failed wrong-weight-axis attempt is retained verbatim as a supplement;
it completed no operator and exited1. It is not a complete campaign.

Numeric source: clean public `73dd37a5135d60bcd6103aaf0d40d3e2676989c7`.
The reference uses200MiB/no swap/one CPU, peak RSS125,340KiB, with no Torch,
model construction, downloads or tensor copies. All twelve old-hybrid source,
integer/source-scaled and final output identities reproduce. The coarse source
query exactly matches the existing division-based affine8 encoder.

With original hashed inputs/checkpoint restored, use fresh directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_affine_shared_refinement.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --hybrid results/range-carry-precision-20261206/report.json \
    --output results/fresh-shared-affine-refinement
```

Audit with `scripts/audit_affine_shared_refinement.py --source .../report.json
--output results/fresh-shared-affine-audit`. It independently reconstructs
queries and source/correction work without calling the carrier/encoder/receiver.
It does not rerun receiving products or neural quality. Four real-record
corruptions are rejected;51 affected source and16 focused probe tests pass.

New codes permit magnitude510/HIGH magnitude2. This changes the fine quantizer;
old symmetric9 quality, its signed overflow codec and packet/arena proof cannot
be silently inherited. More affine corrections and two integer queries remain
paid. Results are frozen local errors/work, not full-network quality, physical
traffic, energy or established novelty. Hardlinked evidence is immutable.
