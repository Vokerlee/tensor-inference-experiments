# Complete static operator spectra

The 223,822-byte capsule retains the full report and every smaller-Gram spectrum
for 8 prespecified complete weight operators, 2 weight variants and 2 output-domain
geometries. It contains no checkpoint payloads or activations. The committed
`scripts/full_operator_cases.json` identifies the exact pinned model revisions,
complete safetensors header hashes, selected tensor shapes and byte intervals.
Only 49,142,016 selected parameter bytes were read on the transient hosted runner;
no whole model was fetched or uploaded, and no parameter cache was copied locally.

`manifest.json` binds all 10 members and the capsule. `audit.json` records independent
parameter decoding, reconstruction and Gram assembly for all 32 spectra. Shared
NumPy/LAPACK is a trusted numerical backend; this is not certified spectral arithmetic.
`runner.json` binds the actual successful run, immutable source/tag and resource
limits. Hosted CPU timing is unrelated to target hardware timing or energy.

`run-log.json.gz` plus `evidence.zip` reconstruct the exact original job log using
`scripts/research_log_archive.py restore`, including the original capsule payload.
The log contains dependency versions, process resource measurements and source hashes.
Payload-deduplicated log metadata is local byte processing, not a local numerical audit.

Read [the interpretation](../../2026-12-11-full-operator-geometry.md) before using
the figures: affine bias, nonlinear GLU branches, full-output quantization scales,
consumer normalization domain and numerical conditioning limit what follows.
