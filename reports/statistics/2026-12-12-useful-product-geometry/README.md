# Useful-product source-key geometry evidence

[Successful run48951349579](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48951349579),
job150559093803, source `fb94681842e89e8f7e5041cf76c948187c1bcaeb`:
five tests, independently replayed1056row/bit cases and50928extra-key candidates.

- `evidence.zip`: full losslessly compressed `report.json.gz` and `audit.json`.
  Decompress the report before passing its directory to the independent auditor.
- `hosted-log.json.gz`: shared lossless log archive; restore with
  `scripts/research_log_archive.py` and the retained capsule.
- `first-attempt-log.txt.gz`: ordinary gzip of the complete first failed job log.
- `first-attempt.json`: first auditor receipt and exact report reconstruction.
- `manifest.json`: capsule/member/source/parent hashes and both run identities.

First run48951182920 completed tests, producer and independent auditor, then
failed only on the uncompressed8MiB capsule limit. A packaging-only fix gzips
the report after audit, checks byte-exact decompression, and retains the same
encoded capsule limit. The16,177,560-byte report fits in a3,066,418-byte capsule.
Replacing only the successful report's experiment revision reconstructs the
first report byte-for-byte against its logged auditor SHA256. Numerical fields
are identical; no duplicate first report is stored.

All per-row baseline energies, additional-key energies, coefficients, conditional
source directions, selected-order lag scenarios and budget readouts are retained.
Inputs and fixed receiver statistics remain in the three referenced parents.
No new weights, neural calls, receiving products or random draws were used.

This is an ideal source-only correction screen: exact/free cache values,
correction, constant-direction preparation and true-output denominator. Lag
scenarios are not measured hardware availability. It validates no corrected
native output, final-network error or hardware energy. See the
[interpretation](../../2026-12-12-useful-product-geometry.md).
