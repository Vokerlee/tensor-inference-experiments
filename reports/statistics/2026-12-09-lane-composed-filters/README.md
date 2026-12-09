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
- `validated-replays.zip` retains both complete development-snapshot and clean
  public-source replays, including all 75 adopted lane-mode vectors. Public
  execution commit is `5f8d7677137c8ab3ccadbf1c5f24f26fef59765c`.
  `replay-evidence.json` binds all members. `audit_replays.py` checks every
  cohort array against the historical plans and compares both adapter runs,
  public module identities and the retained random-receiver test record.
  That numerical test checks 624 words with synthetic W7 receivers on the
  actual adopted native sources; it does not measure network quality.

From a clean experiments checkout using the existing pinned dependencies:

```sh
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/replay.py \
    --dataset sana --input-root <restored-inputs> --output <fresh-sana-output>
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/replay.py \
    --dataset wan --input-root <restored-inputs> --output <fresh-wan-output>
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/audit.py \
    --output <fresh-audit.json>
.venv/bin/python reports/statistics/2026-12-09-lane-composed-filters/audit_replays.py \
    --output <fresh-replay-audit.json>
```

Input restoration is described in the preceding capsule. The audit commands
need no input/model files and need Git history for the helper/public commits. Do not
use `python -O`; assertions implement independent checks. Historical prototypes
retain their original paths and are not the portable adapter. No new dependency
set, model weights, captures or formal-note documents are included.
