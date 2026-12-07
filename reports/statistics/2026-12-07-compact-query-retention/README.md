# Compact shared-query and matched-retention evidence

[index.json](index.json) binds four complete compressed statistical reports.
No activation, weight, image or output tensor is copied. The final source
report retains every scientific field of the earlier compact-carrier screen
exactly and adds matched retention; its earlier local revisions remain private.
Actual logs and [resource profiles](resources.json) retain the bounded run data.

## Reproduction

Use the pinned parent captures from
[header-endpoint evidence](../2026-12-07-header-endpoint-receiver/README.md) and
[bounded LTX evidence](../2026-12-07-bounded-ltx-refinement/README.md). Their
report hashes, input containers and checkpoint revisions remain required.
Fetch `origin/dev` as well as `master`: executed source revisions are retained
on the development branch. Reports record every executed script SHA256.
The final source/retention run uses clean `fd5ca3d8`; the headroom oracle uses
`9efa5591`; producer and independent receiving replay use `6a9aeb7f`.

From the experiment repository with its pinned environment, use fresh outputs:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_compact_shared_queries.py \
    --source results/header-endpoint-cohorts-20261207/report.json \
    --output results/fresh-compact-retention
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_fine_center_headroom.py \
    --source results/header-endpoint-cohorts-20261207/report.json \
    --output results/fresh-center-headroom
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 --extra-coarse-center \
    --output results/fresh-coarse-center-ltx
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-coarse-center-ltx/report.json \
    --output results/fresh-coarse-center-ltx-audit
```

The 336 source cases cover 364 groups and 29,687,808 values. Independent
coarse arithmetic and direct half-step queries match; both quarter12 and
joint10 matched arenas reconstruct every required query exactly. Existing
source decisions remain fixed before the optional fourth candidate is tried.
Twelve receiving calls preserve six old baselines; the independent dense
oracle checks 196,608 final words and 7,864,320 integer words, all chains,
metrics and work. The focused combined suite passes 112 tests.

## Interpretation limits

The extra coarse-derived candidate is weak on these cases; even the complete
bounded center oracle leaves little source-quality headroom. It is not a new
interval theorem or a demonstrated hardware energy optimization. The source
SSE improvement reverses at one FFN receiver, so source error is not task error.

Joint10 saves 16.67% against an always-retained quarter12 payload. With matched
post-decision selective retention and actual directory/mode/zero bytes, savings
are only 2.79% SANA, 0.39% LTX attention, and 10.35% LTX last FFN. These arenas
exclude common scale/final-center metadata, initial staging and final LOW/HIGH
materialization. Direct final-format storage is another baseline; neither
carrier is asserted optimal after the decision. Source order and nonterminal
holding/replay remain relevant before the decision.

Independently aligned row payload transfers are equal for both serialized
layouts on these cases. Contiguous 256-byte counts are ideal byte lower bounds,
not bank schedules. Prefix numbers concern fine-only stages after the full
current-range header; normalization/coarse work persists. No device cycles,
area, physical energy or changed complete neural trajectory is measured.

Runs use a 200 MiB/no-swap/one-CPU scope and live host-space guard. Receiving
runs encounter cgroup page-cache reclaim, with no OOM or OOM kill; CPU VmHWM
stays below 102 MiB. No model or package download is performed.
