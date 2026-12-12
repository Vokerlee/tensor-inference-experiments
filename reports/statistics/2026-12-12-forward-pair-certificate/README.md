# Complete forward pair/Cauchy certificate evidence

Successful [run 48947322702](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48947322702),
job150546103983, source `a51ca1c09d4dd0d89b29b6a977051019096811f0`:
five tests and independent replay of 709632 exact pair-energy/root checks,
eight full forward receivers, 352 source rows and 1056 row/bit records.

- `evidence.zip`: successful full `report.json` and independent `audit.json`.
- `hosted-log.json.gz`: exact successful log in the shared lossless archive format.
- `first-attempt-evidence.zip`: complete producer output from failed run48947062986.
- `first-attempt-log.json.gz`: exact failed log, including the signed-zero identity traceback.
- `manifest.json`: source, parent, capsule and member hashes; failure explanation.

The producer's numerical fields are identical across attempts. The auditor fix
preserves signed zero for source identity, separately from rational values.
The shared `scripts/research_log_archive.py restore` reconstructs each log with
its corresponding capsule. Original sources and exact pair coefficients remain
in the three referenced parent capsules rather than being duplicated here.

These are optimistic bounds for a fixed adjacent-pair triangle/Cauchy class.
The IEEE Gram-formation enclosure is conditional; the true-output denominator
and numerical spectral control are explicitly offline diagnostics. No hardware
policy, energy improvement or final-network guarantee is established. See the
[interpretation and stop decision](../../2026-12-12-forward-pair-certificate.md).
