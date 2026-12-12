# Fixed output-direction projection headroom

[Run48954508849](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48954508849),
job150569212805, source `b12834bc8427292197537a9cd9e23a412d2087ac`:
three tests and independent exact replay of1056row/bit cases and479232rational
corrected output entries. No failure or retry occurred.

- `evidence.zip`: every coefficient, cross term, direction norm, error sum,
  comparison, budget readout, aggregate and independent `audit.json`.
- `hosted-log.json.gz`: full successful log in the shared lossless archive format.
- `manifest.json`: capsule/member/source/parent hashes.

Restore the log with `scripts/research_log_archive.py` and the retained capsule.
Exact integer products remain in the referenced parent, without duplication.
No new weights, receiving product, Gram, eigensolve, capture, network or random
draw is used. The cross term uses an offline reference, and the equivalent
prepared dual vector is not constructed. This is ideal headroom, not a native
policy or a final-network/energy result. See the
[interpretation](../../2026-12-12-prepared-output-projection.md).
