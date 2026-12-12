# Complete packet-local pairing-class comparison

See [the interpretation](../../2026-12-12-pairing-class-floor.md).

`evidence.zip` retains eight NPZ files, `report.json` and independent `audit.json`.
The files contain every per-column Q256 correlation ceiling and partner,
positive floor word, ordered FP64 RNE error output, exact rational squared norm,
rounding allowance, lower/upper comparison and exclusion. Full integer Grams
are bound by identities and independently reconstructed from the unchanged
pinned weight intervals; model parameters are not duplicated in this folder.

Run 48921506116 / job 150461594110 passed five tests and complete independent
replay at `1c0b86025b75e4535d1d0c4a0c3f2f3907943e8b`; source tag
`snapshot/pairing-class-floor-2026-12-12` retains that source.
`manifest.json` binds all members and immutable parent capsules.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-pairing-class-floor/hosted-log.json.gz \
    reports/statistics/2026-12-12-pairing-class-floor/evidence.zip \
    /tmp/pairing-class-floor.log
```

The proof uses the stated IEEE FP64 reference model, fixed P256 marginals and
independent packet-local pairs. This is not a certification of native chip
arithmetic, full-network quality, energy, hybrid RNE/pair policies or novelty.
