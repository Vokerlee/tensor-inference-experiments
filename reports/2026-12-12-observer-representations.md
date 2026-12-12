# Exact byte planes improve the observer comparison, but not its issue count

With the same fixed receiving outputs and quality contract, exact prepared
coefficients in two signed-byte planes cost **1.172484** high-baseline issue
units under the primary cheap source-norm bridge and fresh row preparation.
The finite-dither alternative costs **1.203734**. Both cost **1.141234** with
the stronger, fully paid source-norm bridge. These exceed the high baseline;
they do not establish an energy loss, since precision and other work differ.

This comparison isolates a useful implementation choice: two exact63-column
digit blocks fit the same N128 panel as63 dithered columns,63 correction
columns andone centering column. Coefficient approximation is therefore not
required to obtain the cheaper integer query in this geometry. The INT8
residual input still needs its separate approximation allowance.

## Executed evidence

[Run48902196430](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48902196430)
passed **27 tests** at`f89726f61b690eb44cf21230f85c2428976c5447`.
Independent replay checked709,990 direct scalar/observation words,
hash-bound full frames containing1,441,792 words,256 exact native observer
error enclosures,4,096 decisions and the reported prepared/runtime/resource
ledgers. Full frames are reproducible from the retained inputs and hashes;
observations and decision arrays are stored directly.

[Complete evidence](statistics/2026-12-12-observer-representations/) retains
all eight groups, sixteen old sign banks, two representations, two receiving
bridges, four tolerances, two risk scopes and six preparation scenarios.
Capsule2,688,282B SHA-256:
`209bcfeb22582e8e3b169b57418dfcd0d5f1e65b64130a70e03a42888e704b84`.
Report SHA-256:
`aa7995fbe10305b402f078f31cd5837bc74e2498b5a6f092e967432fd83bf65b`.
Full report/audit JSON is inside the capsule. The final log is exactly
reconstructible; the initial failed-run log is retained separately.

Four authenticated weight intervals totaling20,496,384 bytes were fetched
on the bounded standard hosted CPU runner. No model execution, new activation
capture, local numerical job or local parameter download occurred. Producer
21.62s/338,792KiB RSS and auditor10.82s/265,256KiB describe reproducibility,
not the accelerator. The old sign banks and candidate quantizer are unchanged.

## Same decision, different observation representations

For source X, nearest A8/POT candidate Q and fixed W8 weight matrix W, define
D=Q-X and its nearest integer-grid approximation D8 with step Delta/128.
The new proposed signed8 K256/N128 core observes D8 using either exact
balanced-byte coefficients of WᵀR or the previously validated finite-dither
bank. D8 and Q are fixed before the current63 sign directions R.

The exact path assembles`Olow+256*Ohigh`. The dither path assembles
`Oq-Ou/256-Oones/512`. Both emit128 FP32 scalars per physical row. INT32
K256 tile sums and normal POT conversions are exact; ordered FP32 merges
and final assembly have explicit componentwise rounding allowances.

Prepared code-square sums are exact within INT32 under the checked component
bound. Conversion, upward root, scaling, digit encoding and fresh dither work
are counted. Fixed-weight norm/L1 metadata initialization is recorded per
weight version; its lifetime/amortization is unspecified, not assumed free.

The target discrepancy is still between the same emitted HIGH and LOW
receiving outputs. The gate adds the receiving-arithmetic radius and
`sum_g ||D-D8||F_up * ||W_g||F_up` to the randomized observation bound.
The primary source encoding allowance uses the known Delta/256 coordinate
limit. Its finite-dither alternative uses the same conditional enlarged-mean
argument as the parent finite-law study; no noise variance is subtracted.

Two receiving bridges use existing quantizer maxima or full source/candidate
norms. The latter pays all reductions. Both pay the candidate output norm,
complete LOW execution and complete fresh-bank preparation. No additional
complete receiving GEMM is used by the runtime controller. Exact products
in the auditor are offline verification only.

## Admissions at5% and invocation-union risk

| SANA group | Previous BF16 observer | Exact planes, maxima | Dither, maxima | Either, full norms |
|---|---:|---:|---:|---:|
|02|16|16|16|16|
|03|16|0|0|0|
|04|2|0|0|0|
|05|16|16|16|16|
|06|1|0|0|0|
|07|16|13|10|16|

Counts are out of sixteen saved banks. ConvNeXt controls are geometrically
OFF and serve HIGH regardless of diagnostic acceptance. No inaccurate served
admission was observed in the frozen test; this is not a native RNG or
distributional failure-rate guarantee.

Each SANA capture contains one actual16-row group from an M1024 invocation.
Preparation is amortized over its64 groups, but the other63 outputs are not
measured or replicated. These means describe six selected groups, not actual
complete-invocation quality/cost. Always-A8 still meets the frozen local5%
comparison on all eight cases at issue ratio12/23; the controller does not
beat that softer-contract corpus baseline.

The tests also include a constructed unsafe source with exact positive
reference2^-12 and LOW result1/64, relative discrepancy63. This demonstrates
why an always-low policy's success on the saved corpus is not a universal
accuracy contract. It is not a neural model or a performance benchmark.

## Separate work and energy accounting

Fresh-row mean issue fractions, including full HIGH fallback when rejected:

| Representation / bridge | HIGH, including preparation | LOW / observer | Sum |
|---|---:|---:|---:|
|Exact / maxima|0.592773|0.579710|1.172484|
|Exact / full norms|0.561523|0.579710|1.141234|
|Dither / maxima|0.624023|0.579710|1.203734|
|Dither / full norms|0.561523|0.579710|1.141234|

For exact/maxima, the compute-only price condition under a uniform HIGH
issue price is `LOW/HIGH price < 28773/40960`, before incremental costs.
This is a symbolic break-even condition, not an estimated hardware price.
Actual models may price preparation, fallback, memory levels and active MACs
separately. Compare a nonoverlapping price vector against both policy and
baseline work vectors; do not identify issues with joules or double-count
memory already included in a composite issue price.

For this case the widened-RHS programming control adds179,184–228,864 bytes
per group. Its RHS interface is a declared conservative scenario, not a
measured device contract. Native packed-byte programming needs its own
explicit scenario. LHS transfers, full FP32 returns, padded MAC slots,
nonzero product opportunities and logical random symbols are retained.
Logical symbol counts are not a measured PRNG implementation cost.

FP32 tile-result updates are counted for baseline and policy. A uniform
serialized128-lane controller model gives2.097949 for exact/maxima when
result updates belong to the array service. If all result updates also
share that VPU, the correspondingly enlarged baseline gives1.635216.
Neither is chip timing: division/root/lookup latencies, overlap and placement
remain unspecified. Initial zero additions and physical128-column updates
are included consistently. The device's64MiB general memory is on-chip;
shared2MiB argument and2MiB result arenas still need explicit staging and
buffer lifetimes. No full-stream capacity or schedule proof is supplied.

## Initial replay failure and limits

[Initial run48901829942](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48901829942)
passed25 tests and completed its producer, then failed candidate identity:
the independent decoder preserved negative zero after floating rounding,
whereas decoding stored integer codes canonically produces positive zero.
The replayer now converts through integer codes, with a bit-pattern regression.
The failed source and complete log are preserved. Its full NPZ capsule was
not exported by the old fail-stopping workflow; no claim of retaining those
initial bytes is made. The workflow now exports any existing partial result
directory even after a failed replay. Final results are independently checked.

Exact slicing, finite dither, generic norm estimation and accuracy-driven
integer arithmetic have established prior art. This study validates a
particular representation/observer contract and its limits. It does not
establish practical energy improvement, final network quality, native RNG
independence, custom-device equivalence or a new general estimator.
