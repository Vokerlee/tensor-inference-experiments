# Isolate one coordinate before sharing the other three scales

A source-only screen tests an intermediate grid between four independent
Winograd-coordinate scales and one common inverse-axis scale. The largest
current coordinate range keeps its own scale; the other three share a containing
symmetric INT8 scale. This preserves much of the source reconstruction quality
lost by sharing all four. It has not yet been connected to an executed inverse,
complete neural forward or paid hardware schedule.

The screen reuses 48 hash-bound SANA decoder patch sets, 76 K<=256 groups and
17,891,328 FP32 transform coefficients from two captured inputs. No weight
checkpoint or matrix product is needed. Both axes use the previously checked
FP32 horizontal frontend. A deployed encoder would observe current ranges,
retain values until its decision, then encode only the chosen grid. This
reference computes every control for offline evaluation; SSE never selects a
runtime mode. Mode/index metadata and observer/retention costs remain additional.

| Source grid | Relative L2, row | Relative L2, column |
|---|---:|---:|
| Four independent coordinate scales |0.01084886|0.01084886|
| All four shared |0.02026972|0.02096686|
| Existing current R2 guard |0.01088547|0.01089969|
| Existing current R4 guard |0.01105411|0.01109657|
| Isolate current largest range |0.01097417|0.01102407|
| Always isolate fixed index 1 |0.01098744|0.01104354|
| Full / isolate / independent, R2 |0.01090980|0.01092525|
| Full / isolate / independent, R4 |0.01113489|0.01119243|

The three-mode rule first shares all four when the current largest/minimum
nonzero scale ratio passes a global threshold. Otherwise it isolates the largest
and checks the remaining three against the same threshold. If neither passes,
it retains independent scales. Ties use the first coordinate, and zero support
has explicit rules. No activation calibration or future output is used.

Fixed index 1 is the best observed of all four static isolated-index controls;
the complete evidence retains indices 0, 2 and 3 as well. The current maximum
is index 1 in 71.06% of row groups and 62.78% of column groups. Adapting the
isolated index reduces source SSE relative to fixed index 1 by only about 0.24%
and 0.35%, respectively. Therefore the dynamic-index increment is weak here,
even though isolating one coordinate is substantially better than sharing all
four. A static transform-aware grid is an essential strong comparator.

Each axis has 19,456 four-coordinate decision groups. At R2 the row rule chooses
3,551 independent / 6,899 full / 9,006 isolated groups; column chooses
3,934 / 8,615 / 6,907. At R4 these counts become 1,810 / 12,646 / 5,000 and
1,954 / 14,107 / 3,395. Counts do not establish receiver cost or output quality.

## What this gate proves and leaves open

The implemented quantizer handles fixed or current isolated indices, both axes,
channel tails, zero rows and ties. Independent tests compare three-coordinate
code grids against separately flattened group quantization. No extra matmul is
used to select the grid. The complete associated regression suite passes 604
tests. The source campaign has zero OOM events and about 0.52GiB cgroup peak.

To move scaling through an inverse, the prepared weights must also share the
corresponding axis scale. That coarse-weight error remains; this screen removes
none of it. A useful next test must execute both static and dynamic isolation,
count scale applications and additional inverse additions, and expose any extra
result-plane storage. Moving the isolated contribution directly to spatial
outputs may trade storage for additions and FP32 reassociation. Five scale
operations are a candidate schedule, not an experimentally verified saving.

Generic group quantization, outlier separation and scale factoring are known.
Relevant existing reviewed controls include [FSQ](https://papers.nips.cc/paper_files/paper/2023/hash/400a2e6a82520b690810b97fd67fcc4e-Abstract-Conference.html),
[group-wise Winograd with learned transform scales](https://arxiv.org/abs/2412.19867v2)
and [MicroQonv's source/layout reuse](https://arxiv.org/abs/2609.28358v1).
These comparisons do not yet establish novelty of the proposed combination.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/probe_three_plus_one_sources.py \
  --parent results/raw-winograd-frontends-20261206/report.json \
  --output results/three-plus-one-reproduction
```

The historical work report and captured patches must already exist locally.
[Two immutable statistical payloads](statistics/2026-12-08-three-plus-one-sources/README.md)
retain every control, per-coordinate SSE, code/scale hashes and current mode/index
decisions. They contain no new model, activation or neural-output arrays.
