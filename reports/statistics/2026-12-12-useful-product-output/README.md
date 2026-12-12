# Complete-output correction diagnostics

[Run48952920613](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48952920613),
job150564137374, source `61f5a2eb08aa824071f9810059919203db0b6520`:
six tests, independently replayed1056row/bit cases,9504exact output-error
checks and646272exact product scalars.

- `evidence.zip`: every integer reference/current/constant product, complete
  `report.json.gz` and independent `audit.json`. Expand the report before replay.
- `hosted-log.json.gz`: successful full log in the shared lossless archive format.
- `first-attempt-evidence.zip`: all eight completed producer cases before the
  aggregate serialization failure; its status remains `running`, not validated.
- `first-attempt-log.json.gz`: complete failed log and traceback.
- `manifest.json`: parent/source/member hashes and both run identities.

Each log is restored with `scripts/research_log_archive.py` and its own capsule.
First run48952745828 passed five tests and completed all case products, then
failed converting an exact family sum to decimal text exceeding4300digits.
The fix uses signed hexadecimal numerator/positive hexadecimal denominator
records for family aggregates, without relaxing Python's decimal limit.
All case values and all eight product files are identical across attempts.
The successful run adds independent complete replay and a regression test.

Only the four previously pinned weight intervals are retrieved in the bounded
hosted transient cache and matched to old receipts. No weights are retained in
these capsules, and no whole model is downloaded. Source/grid arrays remain in
the referenced parents. Correction arithmetic and cached products are ideal
exact counterfactuals, not FP32 chip outputs or network-quality measurements.
See the [interpretation](../../2026-12-12-useful-product-output.md).
