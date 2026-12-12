# Finite A8 correction and all execution attempts

Successful [run 48958969214](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48958969214),
job 150583477684, source `4348cc0fcead3365fbbca0c4dd3911de886878a4`:
three tests and independent replay of 1056 row/format cases and 479,232 output
words. All eight groups and FP32/BF16/INT8 dual formats remain included.

- `evidence.zip`: complete report, four prepared-bound files, eight files of
  final FP32 output words and independent audit.
- `hosted-log.json.gz`: complete successful log, losslessly referencing the
  retained capsule through the shared byte archive format.
- `hosted-initial.log.gz`: first failed test-collection log; no result capsule.
- `hosted-r2.log.gz`: second failed test log; no result capsule.
- `failed-word-check.zip`: third run's partial report, before any result case.
- `hosted-word-check.json.gz`: complete third-run log, losslessly referencing
  its partial capsule.
- `manifest.json`: complete member/source/parent hashes, run/job handles and
  earlier-attempt raw-log hashes and failure reasons.

Restore either JSON/GZIP log with `scripts/research_log_archive.py`, operation
`restore`, using its corresponding capsule and a new destination path. The
first two plain GZIP archives decompress directly to their complete logs.
The successful capsule has 1,895,978 bytes and SHA256
`d667b99f316c241c3827251dd06217ee08cb2bca913f90e1ed36dd6279eb1e32`.

The backend is the parent's saved integer A8/K256/ordered FP32 merge, not a
new receiving product or custom-device equivalence claim. Its realized error
is zero in all eight preceding audited groups. The two-round epilogue and
outward guards are finite; the exact reference is the same W8/BF16 product.
No runtime reference, precision-selection, final-network or energy guarantee
is claimed. See the [interpretation](../../2026-12-12-finite-dual-correction.md).
