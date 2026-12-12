# Source-copy spectral floor evidence — 12 December 2026

[Hosted run 48972821836](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48972821836), job150627323645, source `e5cd61acaebfdb4426e724eaf17222a8901e74dc`.
The immutable source tag is `research/copy-frame-source-20261212`.

`evidence.zip` contains the complete report and independent audit: all64
subset lower spectra and all32 one/two-copy partitions for EACH of two
weight variants. No raw parameter, activation or model payload is retained.
`manifest.json` binds archive bytes, sources, handles and owning package pins
printed in the log. Five analytical tests passed. Every subset was replayed
through selected-row SVD, independently of the producer's summed source Grams;
both numerical paths trust NumPy/LAPACK and are not finite spectral enclosures.

`hosted-log.json.gz` retains the exact log through references to the capsule,
including timestamps and stderr. Reconstruct outside the repository with:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-copy-frame-floor/hosted-log.json.gz \
    reports/statistics/2026-12-12-copy-frame-floor/evidence.zip /tmp/copy-frame-hosted.log
```

Only592896 selected parameter bytes were fetched on a standard hosted runner,
within the1MiB budget. No model inference, activation generation, local
numerical work or target-chip time/energy measurement occurred.
Interpretation: [source-copy spectral floor report](../../2026-12-12-copy-frame-floor.md).
