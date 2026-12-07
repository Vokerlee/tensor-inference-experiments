# Current-source byte windows preserve affine9 outputs with different service demands

An implemented source-only selector changes the exact byte representation of
existing affine9 activations. All1088 frozen SANA/LTX projection outputs preserve
their historical FP32 results, BF16 stores and source/weight grids. Two complete
SANA header-window trajectories also preserve every modified projection and
final latent. A complete stronger binary-threshold control verifies that the
ordinary variant can reduce both array vectors and sparse weight-row reads.
This establishes a functional component and conditional resource advantages;
it does not establish a new quantization identity or accelerator energy saving.

## Representation and current-data decision

For one row/current K group, let u∈[0,511] denote the existing unsigned code,
z its integer zero point and s its FP32 scale. Ordinary reconstruction is
s(u−z). Choose an integer anchor a and represent the same code as
u=l+256h+a, with signed-byte l∈[−128,127]. For a∈[128,384], h∈{−1,0,1}.
The ordinary receiving product uses the unchanged scale and an integer
(a−z)SUMW correction, where SUMW is the prepared weight-column sum.

The baseline uses a=128 or384, including the existing complemented-HIGH
route and fused integer-center restoration. Alternatives use a=256 and
a=clip(z,128,384), determined from the current source header. A candidate is
admitted only if its nonzero HIGH count fits threshold L and removes dense
HIGH execution or reduces sparse entries; equal-degree ties may eliminate an
integer-center correction. Otherwise the baseline is retained. The candidate
uses comparisons and bounded counters, without calibration histograms, sorting
or a matrix product to make the decision.

LOW always executes on the INT8 array path. Sparse HIGH executes signed sums
of indexed weight rows; dense HIGH falls back to the required array product.
The current source plan is reused over N128 output panels. All scales, K-group
addition order and final BF16 stores retain their earlier arithmetic contract.

Floating-offset/valid-mean controls have a different contract: their original
raw integer term is (u−128)W. A shifted anchor therefore pays an additional
(a−128)SUMW restoration **before** source and weight scales, followed by its
unchanged floating correction. Ordinary zero-center savings cannot be claimed
for this path. No floating-offset fusion is tested in this study.

## Matched measured work

The following ordinary A9 comparisons use the same source grids and outputs.
Frozen SANA covers56 calls,16 sampled rows/all1152 output columns; frozen LTX
covers12 selected calls, all256 captured rows/fullK/firstN128. The complete SANA
trace covers all1024 rows and56 modified projections of one two-step request.

| Scope and fixed controls | LOW vectors | Dense HIGH vectors, baseline → header | Sparse W-row reads, baseline → header |
|---|---:|---:|---:|
| Frozen SANA, binary16 → header8 | 96,768 | 50,589 →31,482 | 302,022 →295,965 |
| Full SANA, binary16 → header8 | 6,193,152 | 3,237,138 →2,023,227 | 19,930,248 →19,113,723 |
| Frozen LTX attention output, binary32 → header8 | 24,576 | 21,597 →21,186 | 35,515 →17,355 |
| Frozen LTX final FFN, binary8 → header8 | 98,304 | 16,255 →15,959 | 255,891 →257,809 |

Full ordinary SANA has12.87% fewer LOW+HIGH vectors and4.10% fewer sparse W-row
reads than the stronger binary16 control. Nonzero integer-center vector uses
fall from6,177,402 to3,462,120. Extra observer/selector/sign costs remain, so
this is not domination in every resource. The FFN result in LTX is weak: larger
binary thresholds already explain most of its benefit, and the shifted window
adds little. Preserve this unfavorable case rather than generalizing SANA.

Against the earlier binary4 full SANA path, HIGH falls from4,998,681 to2,023,227,
but sparse W-row reads rise from2,725,479 to19,113,723. The latter corresponds
to2,446,556,544 logical bytes of 128-byte row service. It is not necessarily
physical SRAM traffic: cache, register/broadcast reuse and banking need a
specified implementation. Comparing only the removed array work would conceal
this major tradeoff.

Full FP32-range/valid-mean header8 uses2,022,669 HIGH vectors,19,116,531 sparse
W-row reads,3,439,755 additional integer-center vector uses and all6,193,152
original floating-offset vector uses. It preserves the prior2.4225% final
latent difference; ordinary A9 preserves2.7996%. No VAE is rerun here. The exact
final latents retain the decoder inputs of the
[previous decoded-image study](2026-12-08-sana-decoded-quality.md); that one-prompt
result still does not establish population or semantic quality acceptance.

## Overheads and conditional frontiers

At L=8 each extra capped counter needs four bits, including the overflow state.
The two-candidate header policy therefore needs eight additional counter bits
and two selector bits per source row, plus signed sparse indices/counts. Actual
packing, alignment, retained sources and classifier passes are not implemented
hardware. The functional receiver copies LOW/HIGH/center views: up to66,048B
per M128 context, plus512B for floating restoration. Summed allocation counters
are not simultaneous storage occupancy or a compressed-memory saving.

The independent histogram audit exhausts all257 useful byte intervals offline.
It also compares fixed binary/middle/header thresholds0/1/2/4/8/16/32/64.
The full oracle is excluded from available runtime actions. Source hashes and
all13056 original control records match. A first audit's constant counter-width
estimate is retained and explicitly superseded by the threshold-dependent one.

The work-frontier calculation uses exact rational intersections. One array
vector is a count unit; r prices one sparse W-row service and a second parameter
prices integer-center work. Every fixed binary threshold is a comparator,
rather than only the earlier limit4. For example, with r=1/16 and unpriced
center work, the best fixed header control reduces this conditional work score
by16.41% for frozen SANA,4.57% for LTX attention and only0.26% for LTX FFN.
At r≥1/2, none improves the two-resource baseline envelope for these samples.
These are sensitivity coordinates, not calibrated silicon costs; the remaining
score margin is the maximum affordable additional overhead, not guaranteed gain.

Binary/ternary HIGH operands also have different switching from arbitrary LOW
bytes. Counting their array vectors equally is not a physical energy model.
Weight residency, selected-row service, result joins, formatter passes and
source/output ports must be priced before selecting a hardware implementation.
The current projection hooks do not implement compressed GENERAL/ARG storage.

## Prior work and evidence boundary

[Panacea, SectionsIII-A–III-D](https://arxiv.org/html/2412.10059v1) already combines
frequent-slice skipping, compensation and distribution-dependent slicing, with
calibration selecting representation parameters. [SPARQLe, Sections3.1–3.3](https://arxiv.org/html/2606.00365v1)
already provides exact dense/sparse activation decomposition and a shared-array
execution path; its separate clipping enhancement is calibrated or learned.
[OffQ, Sections3.1–3.4](https://arxiv.org/html/2606.07116v1) supplies another
offset/rotation baseline with calibration-derived transforms. Neither generic
offsetting nor bit decomposition is a contribution claim here. A current-group
policy still requires a mechanism-level hardware and prior-work comparison.

The [count capsule](statistics/2026-12-08-affine9-byte-window-counts/README.md)
preserves the complete exploratory screen and all oracle/frontier statistics.
The [execution capsule](statistics/2026-12-08-affine9-byte-window-execution/README.md)
preserves frozen receivers, all three full trajectories, structural audits,
four rejected corruptions and process resources. All406 combined regression
tests pass; changed Python sources pass Ruff. Torch uses3GiB/no swap and a live
4GiB Windows-space guard; small audits use200MiB/no swap. Both complete-model
runs encounter cache-cap reclaim but zero OOM events. No model or tensor/image
archive is downloaded or added. The redundant119MiB raw exploratory JSON was
removed only after its complete compressed payload and original hash verified.

## Reproduction

Use the existing pinned captures/checkpoints and the archived audit payload.
Executed numerical sources are retained by
`snapshot/affine9-byte-window-2026-12-08`. Under the same bounded process limits:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_byte_window_receivers.py --network sana --oracle-counts results/affine9-byte-window-audit-v2-20261208/report.json --output results/window-sana-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_byte_window_receivers.py --network ltx --oracle-counts results/affine9-byte-window-audit-v2-20261208/report.json --output results/window-ltx-replay
```

For a complete trajectory, `probe_sana_ragged_trajectory.py` accepts
`--byte-window-family header --sparse-limit 8` and the existing dense-evidence
report. The stronger control uses `--byte-window-family binary --sparse-limit 16`.
Historical native/sample/repeat and full modified-output gates remain enabled.
