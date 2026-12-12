# No-draw internal-observer opportunity ceiling

Complete per-trajectory range sums, finite-tail allowances and all 1728
necessary gate decisions are in `evidence.zip`. No random sample, neural
inference, new rounding trace or product was generated. This is a deliberately
optimistic opportunity bound for the specified fixed-trace sampler and
Hoeffding gate, not achieved coverage or a lower bound for all observers.

- Source: `70d88bd6c7864f9362d810e8387c411c5abd7cec`.
- Successful [run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48938767096), job150518384392: four tests and independent integer-lattice verification of all432 trajectories/1728 decisions.
- First [run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48938686594) failed at test collection because the test omitted the scripts import path. No numerical diagnostic ran; `failed-validation-log.zip` preserves the full downloaded logs. The explicit test-path fix is included in the successful source.
- `manifest.json`: exact source, parent and member hashes; validation attempts.
- `hosted-log.json.gz`: lossless capsule-deduplicated successful log. Restore byte for byte with `scripts/research_log_archive.py restore` and this capsule.
- Parent: `../2026-12-12-intrinsic-roundoff/evidence.zip`, already independently audited. Original model inputs and internal arrays are referenced rather than copied.

Fixed t2, maximum sampled depth8, alpha1e-3; the necessary screen uses
7<log2000 to weaken its radius. Exact Fraction state is optimistic. CPU times
and source/storage widths do not measure accelerator cycles or energy.
All actual-safe and deterministic comparison counts are labels from the parent,
not information supplied to the proposed runtime observer. Zero-reference
cases remain undefined for the relative gate; the free bonus is an oracle
assumption used only to strengthen the opportunity exclusion.
