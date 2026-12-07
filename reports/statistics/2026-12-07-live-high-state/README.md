# Live HIGH state and fixed-precision controls

[index.json](index.json) binds four full statistical reports: unchanged
endpoint HIGH transitions; raw uniform-affine9 HIGH execution; four
representation/reuse controls; and the equivalent polarity-pruned observer.
No activation, weight, image or output tensor is copied. [Resources](resources.json)
and actual logs retain successful run/test evidence. All 144 focused tests pass.

Executed source revisions: endpoint `a544e794`, raw affine9 `80777b62`,
representation controls `8f374bb6`, polarity shortcut `30a1870c`. These are
retained in `origin/dev`. Restore the parent data from
[header-endpoint evidence](../2026-12-07-header-endpoint-receiver/README.md).
Then use fresh output directories with the pinned environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_live_carry_state.py \
    --source results/header-endpoint-cohorts-20261207/report.json \
    --output results/fresh-endpoint-live-state
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_binary_high_state.py \
    --source results/header-endpoint-cohorts-20261207/report.json \
    --output results/fresh-affine9-live-controls
```

All 336 entries/364 groups use original frozen values/order. Endpoint LOW/HIGH,
centers, steps and formats match previous identities. Its real byte packets
round-trip and match an independent dense difference oracle. Synthetic signed
W8 products verify numerical correction replay; no actual receiving weights
are loaded by the corpus screen.

The affine9 study independently matches all codes/steps/zero points to direct
arithmetic, then uses raw/direct, raw/live, tail-compensated/direct and
compensated/live controls. Tail compensation preserves `LOW+256*HIGH+center`
exactly and counts changed offset rows. The final polarity shortcut leaves
chosen routes/work unchanged but removes unprofitable signed comparisons;
both full records remain. Affine9 packet-byte fields are proposed layout
inventories, not an implemented serialized wire format.

All contexts are cold and refer to one active padded N128 weight bank. LTX
contains four sampled tokens per K group; SANA retains its sampled window
order within each plane. Results do not establish full-stream reuse, physical
ports/registers/queues, energy or complete generated-output quality. Frequent
slice compensation and differential reuse are established mechanisms; no
novelty claim follows from their identities.

Numerical runs use200MiB/no swap/one CPU and a live2.5GiB host guard. Some early
screens encounter page-cache reclaim, with no OOM or kills; final polarity
and combined tests have no cap events. See the
[interpretation](../../2026-12-07-live-high-state.md) before treating component
work savings as whole-inference improvement.
