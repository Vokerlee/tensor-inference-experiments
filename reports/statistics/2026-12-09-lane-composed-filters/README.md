# Lane-composed filter records

The [report](../../2026-12-09-lane-composed-filters.md) states the algebraic
capability, conservative alignment rule and weak native cost results.

- `results/` retains complete byte-preserved native prototype reports.
- `row-plans.zip` preserves every cohort decision for all 174 operators, with
  prior/selected costs, decoder choice and fixed-catalogue availability.
- `development-history.zip` retains the exact constructed witnesses, code,
  stronger controls, failed first parser source/log and guarded execution logs.
- `evidence.json` binds all members and the clean pinned helper checkout.
- `audit.py` checks hashes/public modules, reconstructs chosen-cost totals from
  plans and independently executes 8,192 constructed FP32 output words.
  Native eligibility counts require input replay; they are not proved by an
  archived-count audit. `audit.json` records that explicit boundary.
- `replay.py` is the portable adapter. It reads the
  [preceding capsule](../2026-12-09-bounded-filter-catalogue/README.md) for the
  original manifests/catalogue and baseline costs. It additionally records
  every adopted K-lane mode, not only the historical cohort choices.

From a clean experiments checkout using the existing pinned dependencies:

```sh
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/replay.py \
    --dataset sana --input-root <restored-inputs> --output <fresh-sana-output>
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/replay.py \
    --dataset wan --input-root <restored-inputs> --output <fresh-wan-output>
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/audit.py \
    --output <fresh-audit.json>
```

Input restoration is described in the preceding capsule. The final command
needs no input/model files and needs Git history for the helper commit. Do not
use `python -O`; assertions implement independent checks. Historical prototypes
retain their original paths and are not the portable adapter. No new dependency
set, model weights, captures or formal-note documents are included.
