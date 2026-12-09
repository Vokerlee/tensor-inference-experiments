# Bounded short-filter catalogue evidence

The [report](../../2026-12-09-bounded-filter-catalogue.md) states the restricted
coefficient class, numerical contract, unchanged source population and costs.

- `catalogue.json` records all 46 schemes and the clean generator source identity.
- `results/` contains complete prototype and public JSON receipts, compressed
  without rewriting their contents.
- `row-plans.zip` contains 174 prototype/public pairs of operator arrays. These
  are independent execution receipts, not duplicated model tensors.
- `input-manifests/` binds the original arrays, layouts and parent captures.
  Restore inputs as described in the [preceding capsule](../2026-12-09-single-mix-filters/README.md);
  no new capture or model download is needed for saved-input replay.
- `development-history.zip` retains the exact-search, finite audit, prefix tests,
  constructed witnesses, historical probe, original failures and resource logs.
  Historical scripts retain their original paths; the portable CLI is in `scripts/`.
- `evidence.json` binds all payloads and ZIP members, per-row equivalence and
  execution resources. `audit.py` independently checks those identities, public
  source blobs, coefficient tensors and all aggregate/per-row choices.
- `assess.py` recounts the adopted schemes' source/output work and explicit
  hypothetical all-resident reservations; `structural-costs.json` retains it.

From a clean checkout containing execution commit
`d1681113cdd024b88e657f8336492662822bc4f2`, use the existing pinned dependencies:

```sh
.venv/bin/python scripts/generate_filter_catalogue.py --output <fresh-catalogue.json>
.venv/bin/python scripts/probe_filter_catalogue.py \
    --catalogue <fresh-catalogue.json> \
    --manifest reports/statistics/2026-12-09-bounded-filter-catalogue/input-manifests/sana.json \
    --input-root <restored-inputs> --output <fresh-sana-output>
.venv/bin/python scripts/probe_filter_catalogue.py \
    --catalogue <fresh-catalogue.json> \
    --manifest reports/statistics/2026-12-09-bounded-filter-catalogue/input-manifests/wan.json \
    --input-root <restored-inputs> --output <fresh-wan-output>
.venv/bin/python reports/statistics/2026-12-09-bounded-filter-catalogue/audit.py \
    --output <fresh-audit.json>
.venv/bin/python reports/statistics/2026-12-09-bounded-filter-catalogue/assess.py \
    --output <fresh-structural.json>
```

The last two commands require no capture/model files; the audit requires Git
history for the recorded public source. Do not use `python -O`, as independent
checks use assertions. Fresh generation at another commit changes provenance
and catalogue/report hashes; compare algorithm ordering and arrays rather than
expecting identical receipt bytes. Historical source-only W7 assumptions are
not measured receiving weights or network quality. Device energy and latency
remain unmeasured.
