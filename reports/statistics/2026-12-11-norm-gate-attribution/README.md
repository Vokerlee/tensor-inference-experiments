# All-count gate attribution evidence

`evidence.zip` preserves 465,207 bytes in 12 members: report, independent
audit, eight case arrays and two family arrays. `manifest.json` binds each
member and the 4,160,200-byte input capsule. No weights or source draws were
needed. Candidate outputs and bank seeds remain in that input rather than
being duplicated here. Read the [interpretation](../../2026-12-11-norm-gate-attribution.md).

Case `admissions` axes are candidate, numerator, observer, probe risk, budget
and count1..127. `admission_intervals` adds lower/point/upper probability.
`calibration_constants` has candidate/observer/risk/count axes. Numerator
energies, exact-norm and direct-reference membership, geometry spectra and
probe-failure counts remain separate. `probe_energy_summary` has candidate,
count and mean/variance/minimum/maximum axes; full energies can be replayed
from input candidate bytes and seeds.

Case optimal costs have candidate, numerator, observer, risk, budget, layout,
paired price and lower/point/upper cost axes. Every endpoint is optimized
separately across counts, with its own minimizing count. Invalid encoded
plans have infinite probe cost and cannot become free probes. Family arrays
retain always-probe, selective fixed-count and selective per-case-count
optima. Confidence is simultaneous over all 146,304 declared comparisons;
choosing a runtime bank after seeing its outcome is not authorized by it.

`audit.json` records independent SVD geometry, 146,304 admission counts,
4,161,536 replayed projection energy values and all 294,912 old selected
energy controls. Producer/auditor use different geometry calculations,
projection accumulation and threshold/cost formulas; tied minima are checked
by independently verifying the selected value rather than identical indices.

`runner.json` binds the actual successful run/source/tag, owning package pins,
source hashes and resource bounds. `run-log.json.gz` together with the capsule
reconstructs the exact successful log using `scripts/research_log_archive.py
restore`; byte identity was checked. Local work used byte/hash/JSON operations
only; all numerical work and tests were bounded and hosted.

Actual error and full candidate geometry are unpaid offline controls. Their
benefit is neither a runtime implementation nor a native energy or final-task
result. The nearest-even control does not inherit a stochastic source law.
