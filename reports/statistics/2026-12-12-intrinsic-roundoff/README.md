# Complete intrinsic-roundoff information screen

See [the interpretation](../../2026-12-12-intrinsic-roundoff.md).

`evidence.zip` retains `report.json`, `observations.npz` and independent
`audit.json`: all 432 low-precision trajectories, 110592 prefix updates,
GRS/tail/sticky/exponent fields and all 17280 budget decisions. Parent product
words are reused from the immutable prefix-tie capsule rather than duplicated.
`manifest.json` binds every member, parent and tested source.

Run 48936562777 / job 150511188735 passed four tests and independent complete
integer-lattice replay at `4142ba3e5d0a6edd69b63481bdcc5633faaebbac`.
Source tag: `snapshot/intrinsic-roundoff-2026-12-12`.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-intrinsic-roundoff/hosted-log.json.gz \
    reports/statistics/2026-12-12-intrinsic-roundoff/evidence.zip \
    /tmp/intrinsic-roundoff.log
```

This is an optimistic exact-metadata information screen, not an implemented
cheap monitor, full FMA/operand-quantization certificate, network experiment
or hardware-energy measurement. Zero-reference relative cases remain explicit.
