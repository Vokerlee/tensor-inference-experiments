# Single mixed-source filtering statistics

The [experiment report](../../2026-12-09-single-mix-filters.md) defines the
population, reference menus, finite arithmetic and exclusions.

- `index.json` binds two byte-preserved complete JSON reports under `results/`.
- `row-plans.zip` preserves all 174 compressed operator arrays, including five
  per-row costs, both admission masks and the four source exponent planes.
- `input-manifests/` identifies each original native source array, SHA256,
  layout, output-channel count and parent capture report/commit.
- `development-history.zip` retains all five historical prototypes, evidence,
  the failed second fixture's log and the original/corrected fraction metadata.
  These records retain their historical paths and are not the portable CLI.
- `evidence.json` binds every ZIP member, runtime module and resource record.
- `audit.py` independently verifies payloads, re-counts row plans, checks source
  modules against public Git blobs and compares all SANA operators to v5.
- `audit.json` records that audit, including complete per-capture counts.

The clean public execution source is experiments commit
`64e8261e33a71fa367550d96177271a7461f2ea0`. Its requirements are already pinned
in this repository; no extra dependency set is introduced here. From the
experiments root, with the original capture tree restored under `<inputs>`:

```sh
.venv/bin/python scripts/probe_single_mix_filter.py \
    --manifest reports/statistics/2026-12-09-single-mix-filters/input-manifests/sana.json \
    --input-root <inputs> --output <fresh-sana-output>
.venv/bin/python scripts/probe_single_mix_filter.py \
    --manifest reports/statistics/2026-12-09-single-mix-filters/input-manifests/wan.json \
    --input-root <inputs> --output <fresh-wan-output>
.venv/bin/python reports/statistics/2026-12-09-single-mix-filters/audit.py \
    --output <fresh-audit.json>
```

The last command needs no capture/model files. It needs Git history for the
recorded execution commit and uses the installed NumPy dependency. Do not use
Python's `-O` flag: the independent audit deliberately uses assertions.

Original operands are external regenerable inputs and are not duplicated.
For SANA, restore the existing [discovery](../2026-12-02-sana-discovery-common-winograd-observer/README.md)
and [follow-up](../2026-12-02-sana-followup-common-winograd-observer/README.md)
capsules as described there; their native region arrays can populate the
manifest's relative `results/...` tree. Those READMEs also give the original
input capsule, fixed-region settings and capture regeneration command.
Wan parent source commits are `6fa2f686`, `6c425e9c` and `a6b33080` for bear,
short vtest and long vtest respectively. Their `wan_decoder_capture.py` records
pin the checkpoint, input conversion/media and sample settings; see the
[short-clip report](../../2026-12-01-wan-temporal-controls.md) and
[long native reference](../2026-12-01-wan-long-vtest-native/README.md).
Regenerate bounded source windows with those recorded settings if absent,
then verify the manifest hashes before replay. Current-row replay itself
does not load weights or execute a neural network.

The retained random receiving-weight tests check the declared finite arithmetic,
not actual current-network outputs. Counters do not include statistics, banks,
programming or memory service and are not device latency or energy results.
