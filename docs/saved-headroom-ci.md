# Saved precision headroom diagnostic

The workflow `.github/workflows/saved-headroom.yml` reuses two existing
statistics capsules: 20 selected matrix cases and 1,888 rows from ConvNeXt,
SANA and LTX. It does not execute networks, download checkpoints, or rebuild
the tensor engine. Its result is a matrix-local numerical diagnostic.

The complete grid contains activation widths 4, 6 and 8 bits, relative budgets
0.005, 0.01, 0.02 and 0.05, and conditional risks 0.05, 0.01 and 0.001.
It separates the conditional error law, triangle-bound limitations, moment
envelope slack and the information available to ideal spectral queries.
All ranks 0 through 128 are retained. The final partial K group uses its
actual valid length. True output norms, bias energies and spectral queries
are explicitly offline oracles; the credit-only floor is an optimistic
admission ceiling, not a safe upper variance or a deployed controller.

Each run uses one immutable source SHA on a standard public GitHub-hosted
Ubuntu runner. A source-only sparse checkout includes the existing small
capsules. Python is fixed to 3.12.16; NumPy and test dependencies use the pins
from their owning requirements files, including the recorded engine gitlink.
No cache or artifact upload is used. Numerical commands have a 1 GiB address
space limit, a 240-second CPU limit and a 300-second wall timeout, with one
BLAS/OpenMP thread. The entire job has a twelve-minute timeout. These are host
resource limits, not measurements of target hardware speed or energy.

The workflow runs hand-derived tests, the producer and a separate scalar
auditor. The auditor imports neither the producer nor its metric functions.
It checks the actual output masks and aggregates against the original inputs
and replays the spectral brackets conditional on the recorded numerical
spectrum, with an independent SVD consistency check. It does not certify
eigenvalue enclosures or reconstruct the original neural products.

After all checks pass, a small deterministic ZIP containing the report,
per-case arrays, source snapshots and audit is encoded between
`BEGIN_RESEARCH_CAPSULE` and `END_RESEARCH_CAPSULE` in the job log. Its header
records its byte count, SHA-256 and member count. Retrieval must verify those
values before unpacking. The uncompressed and compressed result are each
limited to 8 MiB. This preserves the complete result without model data or
storage-billed Actions artifacts. Original run logs can be retained as gzip
with both raw and compressed hashes.

For source integration, a dedicated `ci/headroom-validation-*` branch can
trigger the workflow before publication. A successful tested source is kept
under an immutable snapshot tag; individual source changes then pass through
separate master PRs. Manual dispatch takes a complete `source_revision` SHA.
Local WSL resource guards remain unchanged; hosted validation does not imply
that local numerical work is safe.

## Finite-law exponential comparison

Manual input `diagnostic=mgf`, or a dedicated `ci/mgf-validation-*` integration
branch, selects the separate MGF producer, supporting-line/scalar auditor and
analytical tests. The original moment/rank diagnostic remains available as
`diagnostic=moments`; the new job does not rerun it as fresh evidence.

The MGF screen uses the same cases and full width/budget/risk grid. It compares
Hoeffding proxies, a finite-law variance-ratio proxy and a universal concave
source-law hull built from Bernoulli exponential coefficients. The existing
saved-headroom result is retained as a hash-bound comparator. No new weights,
activation captures or model executions are needed.

Exponential concentration requires a conditional joint MGF contract; the
declared independent-coordinate/independent-row law is stronger than the
four-wise independence sufficient for the old moment calculation. Numerical
replay does not validate any actual RNG circuit, finite outward rounding,
whole-network risk, hardware speed or energy. A passing observer would still
need a useful decision benefit and an affordable implementation of all its
statistics, metadata and random generation.

## Posterior-norm and fallback-price prescreen

Input `diagnostic=retirement`, or `ci/retirement-validation-*`, selects a third
distinct diagnostic. It reuses audited MGF profiles and original moments to
compare old Cantelli, range-Hoeffding, the source-law hull and their pre-coin
minimum portfolio. It retains all widths, budgets, risks and row/cohort
granularities. No candidate draws or live post-product gate are executed.

The diagnostic classifies a norm-only posterior-gate bracket into three
regions: acceptance throughout the radius event, an unresolved band, and no
acceptance on that event. It then gives zero-observer-cost bounds under
explicit additional-reference prices, weighted by the selected panels' native
issue counts. One minus a cost bound describes remaining observer headroom;
negative values are preserved. In particular K=2880 costs 23 BF16 issues or
12 proposed integer-carrier issues per row, rather than an exact factor two.
A4/A6 use that same carrier, without invented extra native width gains.

Result/source/weight retention bytes and scalar norm work are recorded
separately. Setup, stalls, actual vector-unit rates, random generation and
observer costs are not measured or assumed free. Additional finite-kernel
error allowance is zero for this explicitly optimistic prescreen; source-only
FP64 radii do not establish the needed finite reference/candidate contract.
Neither a positive service-demand headroom nor the norm bracket proves
target-chip energy savings, final-task quality or population generalization.
